// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package j2kgo

import (
	"context"
	"encoding/binary"
	"image"
	"math/bits"
	"unsafe"
)

// 行式滚动窗口逆小波的样本类型枚举
const (
	rollingKindI32 uint8 = iota
	rollingKindI64
	rollingKindF32
	rollingKindF64
)

// 行式滚动窗口逆小波的触发阈值、波次预算与列条带宽度常量
const (
	rollingMinPlaneBytes uint64 = 8 << 20
	rollingWaveMaxBytes  uint64 = 8 << 20
	rollingMaxStripWidth        = 256
	rollingMinStripWidth        = 64
	rollingMinDim               = 16
)

// rollingBand 保存单个子带的按码块行带分桶索引及双槽复用系数缓冲
type rollingBand[T waveletSample] struct {
	bounds      image.Rectangle
	orientation bandOrientation
	cbH         int
	cbHShift    uint
	baseBy      int
	numGroups   int
	slotH       int
	bandW       int
	slotStride  int
	slotCount   int
	precision   int
	scale       float64
	blocks      []*packetBlock
	groupOff    []int
	loadedGroup [2]int
	slotMinY    [2]int
	slot        []T
}

// rollingBandTask 描述单个待解码并写入滚动子带槽位的码块任务
type rollingBandTask[T waveletSample] struct {
	block      *packetBlock
	band       *rollingBand[T]
	slotBounds image.Rectangle
	comp       uint16
	slot       uint8
}

// rollingWaveRunner 保存跨波次复用的滚动逆小波执行上下文，消除波次循环内闭包与变量堆逃逸
type rollingWaveRunner[T waveletSample] struct {
	source         *inputSource
	comps          []rollingComp[T]
	hScratchBuf    []T
	oScratchBuf    []T
	oScratchStride int
	tasksBuf       []rollingBandTask[T]
	emit           rollingEmitFunc[T]
	top0           *rollingStage[T]
	w              int
	levels         int
	rev            bool
	kind           uint8
	needHoriz      bool
	stripW         int
	numStrips      int
	baseL          int
	baseH          int
	cntL           int
	cntH           int
	yStart         int
	yEnd           int
	horizActive    int
	horizAssemble  bool
	cursor         rollingTopCursor
	nextCursor     rollingTopCursor
}

// rollingStage 保存单个分量某一分解级的5/3或9/7行式滚动窗口逆小波状态
type rollingStage[T waveletSample] struct {
	bounds     image.Rectangle
	w          int
	h          int
	originX    int
	originY    int
	evenY      int
	lowW       int
	highW      int
	lowCount   int
	highCount  int
	reversible bool
	hlBand     rollingBand[T]
	lhBand     rollingBand[T]
	hhBand     rollingBand[T]
	llBand     rollingBand[T]
	child      *rollingStage[T]
	buf        []T
	hBuf       [2][]T
	hIdx       [2]int
	eBuf       [2][]T
	eIdx       [2]int
	oBuf       []T
	oIdx       int
	o0Buf      [2][]T
	o0Idx      [2]int
	e1Buf      [2][]T
	e1Idx      [2]int
	o1Buf      [2][]T
	o1Idx      [2]int
	e2Buf      [2][]T
	e2Idx      [2]int
	o2Buf      []T
	o2Idx      int
}

// rollingTopState 保存顶层第0分解级单分量的跨波次滚动状态与行号记录
type rollingTopState[T waveletSample] struct {
	buf   []T
	hBuf  [2][]T
	eBuf  [2][]T
	o0Buf [2][]T
	e1Buf [2][]T
	o1Buf [2][]T
	e2Buf [2][]T
}

// rollingTopCursor 保存列条带内顶层垂直滚动窗的逻辑行号游标
type rollingTopCursor struct {
	hIdx  [2]int
	eIdx  [2]int
	o0Idx [2]int
	e1Idx [2]int
	o1Idx [2]int
	e2Idx [2]int
}

// rollingComp 保存单分量的多级滚动窗口树、顶层波次缓冲及编码元数据
type rollingComp[T waveletSample] struct {
	layout       componentLayout
	style        CodeBlockStyle
	roi          uint8
	reversible   bool
	stages       []rollingStage[T]
	top          rollingTopState[T]
	waveL        []T
	waveH        []T
	lowScratch   []T
	slab         []T
	bandGroupOff []int
	bandBlocks   []*packetBlock
}

// rollingRasterCompMeta 保存Raster融合写回所需的单分量裁剪偏移参数
type rollingRasterCompMeta struct {
	comp   *Component
	bounds image.Rectangle
	offset int64
	loAdj  int64
	hiAdj  int64
	lo32   int32
	hi32   int32
	off32  int32
	fLo32  float32
	fHi32  float32
	fOff32 float32
	fBias  float32
	bias32 int32
	fLo64  float64
	fHi64  float64
	fOff64 float64
	fBias6 float64
	bias64 int64
}

// rollingEmitFunc 在列条带L1缓存内消费刚产出的多分量行片段并直接写入最终目标
type rollingEmitFunc[T waveletSample] func(y, x0, cols int, rows [4][]T) error

// rollingKindOf 在行循环外部一次性判定泛型样本切片的具体数值类型
// 返回: uint8 样本类型枚举
func rollingKindOf[T waveletSample]() uint8 {
	var zero T
	switch any(zero).(type) {
	case int32:
		return rollingKindI32
	case int64:
		return rollingKindI64
	case float32:
		return rollingKindF32
	default:
		return rollingKindF64
	}
}

// rollingI32 零开销将已确认具体类型为int32的泛型切片转为强类型[]int32视图
// 入参: s 泛型切片
// 返回: []int32 强类型切片视图
func rollingI32[T waveletSample](s []T) []int32 {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(&s[0])), len(s))
}

// rollingI64 零开销将已确认具体类型为int64的泛型切片转为强类型[]int64视图
// 入参: s 泛型切片
// 返回: []int64 强类型切片视图
func rollingI64[T waveletSample](s []T) []int64 {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*int64)(unsafe.Pointer(&s[0])), len(s))
}

// rollingF32 零开销将已确认具体类型为float32的泛型切片转为强类型[]float32视图
// 入参: s 泛型切片
// 返回: []float32 强类型切片视图
func rollingF32[T waveletSample](s []T) []float32 {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&s[0])), len(s))
}

// rollingF64 零开销将已确认具体类型为float64的泛型切片转为强类型[]float64视图
// 入参: s 泛型切片
// 返回: []float64 强类型切片视图
func rollingF64[T waveletSample](s []T) []float64 {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*float64)(unsafe.Pointer(&s[0])), len(s))
}

// canUseRollingComponents 判断当前同构分量批是否满足行式滚动窗口逆DWT结构与触发条件
// 入参: layouts 分量分区切片, areas 目标区域切片, useCompact 是否使用32位缓冲, workers 并发上限
// 返回: bool 是否启用行式滚动窗口融合路径
func canUseRollingComponents(layouts []componentLayout, areas []image.Rectangle, useCompact []bool, workers int) bool {
	n := len(layouts)
	if n == 0 || n > 4 {
		return false
	}
	b0 := layouts[0].bounds
	levels := layouts[0].coding.levels
	if b0.Empty() || levels < 1 || areas[0] != b0 {
		return false
	}
	rev := layouts[0].coding.reversible
	compact := useCompact[0]
	for c := 1; c < n; c++ {
		if layouts[c].bounds != b0 || areas[c] != b0 || layouts[c].coding.levels != levels || layouts[c].coding.reversible != rev || useCompact[c] != compact {
			return false
		}
	}
	w, h := b0.Dx(), b0.Dy()
	if w < rollingMinDim || h < rollingMinDim {
		return false
	}
	elem := uint64(8)
	if compact {
		elem = 4
	}
	fullSamples := uint64(w) * uint64(h)
	fullMem := uint64(n) * fullSamples * elem
	if fullMem < rollingMinPlaneBytes {
		return false
	}
	estMem, ok := estimateRollingMemory(layouts, elem, workers)
	if !ok {
		return false
	}
	return estMem < fullMem
}

// estimateRollingMemory 保守估算同构多分量行式滚动窗口所需的总工作内存字节数
// 入参: layouts 同构分量分区切片, elem 单样本字节数, workers 并发上限
// 返回: uint64 估算字节数, bool 是否未溢出
func estimateRollingMemory(layouts []componentLayout, elem uint64, workers int) (uint64, bool) {
	n := uint64(len(layouts))
	b0 := layouts[0].bounds
	levels := layouts[0].coding.levels
	w, h := b0.Dx(), b0.Dy()
	rev := layouts[0].coding.reversible
	topSize := layouts[0].coding.precincts[levels]
	topCbH := min(layouts[0].coding.blockSize.Y, max(1, topSize.Y/2))
	waveOut := chooseRollingWaveRows(int(n), w, h, topCbH, elem)
	topRows := uint64(4)
	if !rev {
		topRows = 8
	}
	waveRows := uint64(waveOut + 8)
	perCompElems := (topRows + waveRows) * uint64(w)
	for s := 1; s < levels; s++ {
		sb := reduceBounds(b0, s)
		stageRows := uint64(5)
		if !rev {
			stageRows = 9
		}
		perCompElems += stageRows * uint64(sb.Dx())
	}
	if levels >= 2 {
		perCompElems += uint64(reduceBounds(b0, 1).Dx()) * 2
	}
	for resLevel := 0; resLevel <= levels; resLevel++ {
		size := layouts[0].coding.precincts[resLevel]
		bandSizeY := size.Y
		if resLevel > 0 {
			bandSizeY = max(1, size.Y/2)
		}
		cbH := min(layouts[0].coding.blockSize.Y, bandSizeY)
		shift := levels - resLevel
		if resLevel == 0 {
			bb := subbandBounds(b0, shift, bandLL)
			if !bb.Empty() {
				groups := (bb.Max.Y-1)/cbH - bb.Min.Y/cbH + 1
				perCompElems += uint64(min(2, groups)) * uint64(min(cbH, bb.Dy())) * uint64(bb.Dx())
			}
			continue
		}
		for _, ori := range [3]bandOrientation{bandHL, bandLH, bandHH} {
			bb := subbandBounds(b0, shift, ori)
			if !bb.Empty() {
				groups := (bb.Max.Y-1)/cbH - bb.Min.Y/cbH + 1
				perCompElems += uint64(min(2, groups)) * uint64(min(cbH, bb.Dy())) * uint64(bb.Dx())
			}
		}
	}
	nWorkers := uint64(resolveWorkers(workers))
	if nWorkers > 1 && n*uint64(w)*uint64(h) < 4096 {
		nWorkers = 1
	}
	oScratchPerWorker := uint64(4 * rollingMaxStripWidth)
	if !rev && elem == 4 && b0.Min.Y&1 == 0 {
		oScratchPerWorker = max(oScratchPerWorker, n*16*64)
	}
	scratchElems := nWorkers * (uint64(w) + oScratchPerWorker)
	maxElems := uint64(^uint(0)>>1) / elem
	if perCompElems > maxElems/max(1, n) {
		return 0, false
	}
	totalElems := n * perCompElems
	if scratchElems > maxElems-totalElems {
		return 0, false
	}
	return (totalElems + scratchElems) * elem, true
}

// chooseRollingWaveRows 根据图像宽、高、顶层码块高与分量数自适应选择顶层波次输出行数，兼顾L3局部性与码块组对齐
// 入参: numComps 分量数, w 顶层宽度, h 顶层高度, topCbH 顶层码块高度, elem 单样本字节数
// 返回: int 波次输出行数
func chooseRollingWaveRows(numComps, w, h, topCbH int, elem uint64) int {
	if h <= 1 {
		return 1
	}
	rowBytes := uint64(numComps) * uint64(max(1, w)) * elem
	maxRows := int(rollingWaveMaxBytes / max(1, rowBytes))
	capRows := min(256, max(16, topCbH*4))
	wave := min(capRows, max(4, maxRows&^1))
	return min(h, max(2, wave))
}

// rollingNeedLH 精确计算产出到输出行yMax为止所需的低频与高频输入行终点
// 入参: yMax 输出最大行号, lowCount 低频总行数, highCount 高频总行数, evenY 首行奇偶标志, reversible 是否5/3可逆变换
// 返回: int 所需低频行终点, int 所需高频行终点
func rollingNeedLH(yMax, lowCount, highCount, evenY int, reversible bool) (int, int) {
	if reversible {
		eLast := min(lowCount-1, (yMax+1-evenY)>>1)
		hLast := min(highCount-1, max(yMax>>1, eLast+evenY))
		return eLast + 1, hLast + 1
	}
	e2Last := min(lowCount-1, (yMax+1-evenY)>>1)
	o1Last := min(highCount-1, max(yMax>>1, e2Last+evenY))
	e1Last := min(lowCount-1, max(e2Last, o1Last+1-evenY))
	o0Last := min(highCount-1, max(o1Last, e1Last+evenY))
	return e1Last + 1, o0Last + 1
}

// rollingStageRowNeed 精确计算某级产出到行yMax为止所需子级与高频行范围
// 入参: s 滚动级状态, yMax 输出最大行号
// 返回: int 低频行终点, int 高频行终点
func rollingStageRowNeed[T waveletSample](s *rollingStage[T], yMax int) (int, int) {
	if yMax < 0 || s.h <= 0 {
		return 0, 0
	}
	if s.h == 1 {
		if s.evenY == 0 {
			return 1, 0
		}
		return 0, 1
	}
	return rollingNeedLH(yMax, s.lowCount, s.highCount, s.evenY, s.reversible)
}

// rollingHorizInverse 对单行分离高低频数据执行与全平面逐位一致的水平逆小波变换
// 入参: row 待变换行缓冲（前半低频、后半高频）, scratch 临时行缓冲, originX 行起点横坐标, reversible 是否5/3可逆
func rollingHorizInverse[T waveletSample](row, scratch []T, originX int, reversible bool) {
	w := len(row)
	if w == 0 || (w == 1 && originX&1 == 0) {
		return
	}
	var zero T
	compact := unsafe.Sizeof(zero) == 4
	if reversible {
		if compact {
			r32 := rollingI32(row)
			if w >= 16 {
				waveletRow53InverseI32(r32, rollingI32(scratch), originX)
				return
			}
			if w == 1 {
				wavelet53Inverse(r32, originX)
				return
			}
			s32 := rollingI32(scratch)
			waveletUnpack(s32, r32, originX)
			wavelet53InverseInto(r32, s32, originX)
			return
		}
		r64 := rollingI64(row)
		if w == 1 {
			wavelet53Inverse(r64, originX)
			return
		}
		s64 := rollingI64(scratch)
		waveletUnpack(s64, r64, originX)
		wavelet53InverseInto(r64, s64, originX)
		return
	}
	evenX := originX & 1
	if compact {
		r32 := rollingF32(row)
		if w >= 16 {
			waveletRow97InverseF32(r32, rollingF32(scratch), originX)
			return
		}
		if w == 1 {
			wavelet97InverseF32(r32, originX)
			return
		}
		s32 := rollingF32(scratch)
		waveletUnpackScale97F32(s32, r32, originX)
		lift97PairIntoF32(s32, s32, evenX, -liftDelta32, -liftGamma32)
		lift97PairIntoF32(r32, s32, evenX, -liftBeta32, -liftAlpha32)
		return
	}
	r64 := rollingF64(row)
	if w >= 8 {
		waveletRow97InverseF64(r64, rollingF64(scratch), originX)
		return
	}
	if w == 1 {
		wavelet97Inverse(r64, originX)
		return
	}
	s64 := rollingF64(scratch)
	waveletUnpackScale97(s64, r64, originX)
	lift97PairInto(s64, s64, evenX, -liftDelta, -liftGamma)
	lift97PairInto(r64, s64, evenX, -liftBeta, -liftAlpha)
}

// rollingLift53PredictRow 原位执行单行5/3垂直逆变换偶位预测提升
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func rollingLift53PredictRow[T waveletSample](dst, a, b []T) {
	var zero T
	if unsafe.Sizeof(zero) == 4 {
		simdLift53InvPredictRowI32(rollingI32(dst), rollingI32(a), rollingI32(b))
		return
	}
	d64, a64, b64 := rollingI64(dst), rollingI64(a), rollingI64(b)
	n := len(d64)
	if n == 0 {
		return
	}
	_ = a64[n-1]
	_ = b64[n-1]
	for x := range n {
		d64[x] -= (a64[x] + b64[x] + 2) >> 2
	}
}

// rollingLift53UpdateOutRow 非原地写出执行单行5/3垂直逆变换奇位更新提升
// 入参: dst 输出奇位行, src 源高频行, a 上相邻偶位行, b 下相邻偶位行
func rollingLift53UpdateOutRow[T waveletSample](dst, src, a, b []T) {
	var zero T
	if unsafe.Sizeof(zero) == 4 {
		simdLift53InvUpdateOutRowI32(rollingI32(dst), rollingI32(src), rollingI32(a), rollingI32(b))
		return
	}
	d64, s64, a64, b64 := rollingI64(dst), rollingI64(src), rollingI64(a), rollingI64(b)
	n := len(d64)
	if n == 0 {
		return
	}
	_ = s64[n-1]
	_ = a64[n-1]
	_ = b64[n-1]
	for x := range n {
		d64[x] = s64[x] + ((a64[x] + b64[x]) >> 1)
	}
}

// rollingScaleCopy97Row 执行单行9/7垂直归一化缩放复制
// 入参: dst 目标行, src 源行, isLow 是否为低频行
func rollingScaleCopy97Row[T waveletSample](dst, src []T, isLow bool) {
	var zero T
	if unsafe.Sizeof(zero) == 4 {
		scale := invLiftScale32
		if isLow {
			scale = liftScale32
		}
		simdScaleCopyRowF32(rollingF32(dst), rollingF32(src), scale)
		return
	}
	scale := invLiftScale
	if isLow {
		scale = liftScale
	}
	simdScaleCopyRowF64(rollingF64(dst), rollingF64(src), scale)
}

// rollingLift97Row 原位执行单行9/7垂直提升
// 入参: dst 目标行, a 上相邻行, b 下相邻行, f32 float32系数, f64 float64系数
func rollingLift97Row[T waveletSample](dst, a, b []T, f32 float32, f64 float64) {
	var zero T
	if unsafe.Sizeof(zero) == 4 {
		simdLift97RowF32(rollingF32(dst), rollingF32(a), rollingF32(b), f32)
		return
	}
	simdLift97RowF64(rollingF64(dst), rollingF64(a), rollingF64(b), f64)
}

// rollingLift97OutRow 非原地写出执行单行9/7垂直提升
// 入参: dst 输出行, src 源行, a 上相邻行, b 下相邻行, f32 float32系数, f64 float64系数
func rollingLift97OutRow[T waveletSample](dst, src, a, b []T, f32 float32, f64 float64) {
	var zero T
	if unsafe.Sizeof(zero) == 4 {
		simdLift97OutRowF32(rollingF32(dst), rollingF32(src), rollingF32(a), rollingF32(b), f32)
		return
	}
	simdLift97OutRowF64(rollingF64(dst), rollingF64(src), rollingF64(a), rollingF64(b), f64)
}

// rollingHalfRow 对单行高度为1且奇起点的高频输出行执行折半缩放
// 入参: row 样本行, reversible 是否5/3可逆
func rollingHalfRow[T waveletSample](row []T, reversible bool) {
	var zero T
	compact := unsafe.Sizeof(zero) == 4
	if reversible {
		if compact {
			r32 := rollingI32(row)
			for i := range r32 {
				r32[i] >>= 1
			}
			return
		}
		r64 := rollingI64(row)
		for i := range r64 {
			r64[i] >>= 1
		}
		return
	}
	if compact {
		r32 := rollingF32(row)
		for i := range r32 {
			r32[i] *= 0.5
		}
		return
	}
	r64 := rollingF64(row)
	for i := range r64 {
		r64[i] *= 0.5
	}
}

// prepareRollingBand 计算单个子带的滚动单槽几何与量化参数并统计非空码块数
// 入参: layout 分量分区, quant 量化参数, precision 分量精度, resLevel 分辨率级, orientation 子带方向
// 返回: rollingBand[T] 子带元信息, int 分组偏移切片长度, int 非空码块数, error 错误信息
func prepareRollingBand[T waveletSample](layout *componentLayout, quant quantization, precision uint8, resLevel int, orientation bandOrientation) (rollingBand[T], int, int, error) {
	levels := layout.coding.levels
	shift := levels - resLevel
	bounds := subbandBounds(layout.bounds, shift, orientation)
	rb := rollingBand[T]{
		bounds:      bounds,
		orientation: orientation,
		loadedGroup: [2]int{-1, -1},
	}
	if bounds.Empty() {
		return rb, 0, 0, nil
	}
	index := 0
	if resLevel > 0 {
		index = 3*(resLevel-1) + int(orientation)
	}
	step, err := quant.step(index, levels)
	if err != nil {
		return rb, 0, 0, err
	}
	rb.scale = quantizationScale(precision, orientation, step)
	size := layout.coding.precincts[resLevel]
	bandSizeY := size.Y
	if resLevel > 0 {
		bandSizeY = max(1, size.Y/2)
	}
	cbH := min(layout.coding.blockSize.Y, bandSizeY)
	baseBy := bounds.Min.Y / cbH
	lastBy := (bounds.Max.Y - 1) / cbH
	numGroups := lastBy - baseBy + 1
	rb.cbH = cbH
	rb.cbHShift = uint(bits.TrailingZeros(uint(cbH)))
	rb.baseBy = baseBy
	rb.numGroups = numGroups
	rb.slotH = min(cbH, bounds.Dy())
	rb.bandW = bounds.Dx()
	rb.slotStride = rb.slotH * rb.bandW
	rb.slotCount = min(2, numGroups)
	res := &layout.resolutions[resLevel]
	total := 0
	for p := range res.precincts {
		for b := range res.precincts[p].bands {
			band := &res.precincts[p].bands[b]
			if band.orientation != orientation {
				continue
			}
			rb.precision = band.maxPlanes - int(layout.roi)
			for i := range band.blocks {
				blk := &band.blocks[i]
				if len(blk.segments) == 0 || blk.segments[0].retained == 0 {
					continue
				}
				total++
			}
		}
	}
	return rb, numGroups + 1, total, nil
}

// fillRollingBand 使用分量整块Slab与平坦索引切片填充单子带的码块行带索引与单槽视图
// 入参: rb 子带状态指针, layout 分量分区, resLevel 分辨率级, groupOff 预分配清零分组偏移切片, blocksAvail 平坦码块切片剩余区, slot 单槽缓冲视图, cursorBuf 可复用大游标切片指针
// 返回: int 实际写入的非空码块数
func fillRollingBand[T waveletSample](rb *rollingBand[T], layout *componentLayout, resLevel int, groupOff []int, blocksAvail []*packetBlock, slot []T, cursorBuf *[]int) int {
	if rb.bounds.Empty() {
		return 0
	}
	numGroups := len(groupOff) - 1
	rb.groupOff = groupOff
	rb.slot = slot
	res := &layout.resolutions[resLevel]
	for p := range res.precincts {
		for b := range res.precincts[p].bands {
			band := &res.precincts[p].bands[b]
			if band.orientation != rb.orientation {
				continue
			}
			for i := range band.blocks {
				blk := &band.blocks[i]
				if len(blk.segments) == 0 || blk.segments[0].retained == 0 {
					continue
				}
				g := blk.bounds.Min.Y/rb.cbH - rb.baseBy
				groupOff[g+1]++
			}
		}
	}
	for g := 1; g <= numGroups; g++ {
		groupOff[g] += groupOff[g-1]
	}
	total := groupOff[numGroups]
	if total == 0 {
		return 0
	}
	rb.blocks = blocksAvail[:total]
	var cursorStack [64]int
	var cursor []int
	if numGroups <= len(cursorStack) {
		cursor = cursorStack[:numGroups]
	} else {
		if cap(*cursorBuf) < numGroups {
			*cursorBuf = make([]int, numGroups)
		}
		cursor = (*cursorBuf)[:numGroups]
	}
	copy(cursor, groupOff[:numGroups])
	for p := range res.precincts {
		for b := range res.precincts[p].bands {
			band := &res.precincts[p].bands[b]
			if band.orientation != rb.orientation {
				continue
			}
			for i := range band.blocks {
				blk := &band.blocks[i]
				if len(blk.segments) == 0 || blk.segments[0].retained == 0 {
					continue
				}
				g := blk.bounds.Min.Y/rb.cbH - rb.baseBy
				rb.blocks[cursor[g]] = blk
				cursor[g]++
			}
		}
	}
	return total
}

// storeRollingBandBlock 将解码后的码块系数写入子带指定槽位缓冲
// 入参: decoded 已解码码块, blk 码块元信息, band 目标子带, slot 目标槽位号, slotBounds 当前槽位边界, reversible 是否可逆
func storeRollingBandBlock[T waveletSample](decoded *codeBlock, blk *packetBlock, band *rollingBand[T], slot uint8, slotBounds image.Rectangle, reversible bool) {
	var ts tileSamples
	ts.bounds = slotBounds
	buf := band.slotBuf(int(slot))
	var zero T
	compact := unsafe.Sizeof(zero) == 4
	if reversible {
		if compact {
			ts.int32s = rollingI32(buf)
		} else {
			ts.integers = rollingI64(buf)
		}
	} else if compact {
		ts.float32s = rollingF32(buf)
	} else {
		ts.floats = rollingF64(buf)
	}
	storeBlockCoefficients(decoded, blk.bounds, slotBounds, 0, 0, band.bandW, reversible, band.scale, ts)
}

// decodeTask 执行单个滚动子带码块解码并写回目标槽位
// 入参: wctx 上下文, idx 任务索引, scratch 工作槽复用缓冲, reuseBlock 是否复用码块
// 返回: error 错误信息
func (r *rollingWaveRunner[T]) decodeTask(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
	task := &r.tasksBuf[idx]
	comp := &r.comps[task.comp]
	decoded, err := decodePacketBlockWithScratch(wctx, r.source, task.block, task.band.orientation, comp.style, comp.roi, task.band.precision, scratch, reuseBlock)
	if err != nil {
		return err
	}
	storeRollingBandBlock(decoded, task.block, task.band, task.slot, task.slotBounds, comp.reversible)
	return nil
}

// runFastPrep 合并执行低级滚动逆小波展开、waveL与waveH组装及顶层水平逆小波，消除中间同步屏障
// 入参: wctx 上下文, id 工作槽索引, start 起始任务索引, end 结束任务索引
// 返回: error 错误信息
func (r *rollingWaveRunner[T]) runFastPrep(wctx context.Context, id, start, end int) error {
	numComps := len(r.comps)
	w, lowW, highW, originX, rev := r.w, r.top0.lowW, r.top0.highW, r.top0.originX, r.rev
	scratch := r.hScratchBuf[id*w : (id+1)*w]
	if r.horizActive <= numComps {
		for c := start; c < end; c++ {
			comp := &r.comps[c]
			st0 := &comp.stages[0]
			for ri := range r.cntL {
				if ri&15 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				i := r.baseL + ri
				row := comp.waveL[ri*w : (ri+1)*w]
				if lowW > 0 {
					copy(row[:lowW], comp.getChildRowPreloaded(1, i))
				}
				if highW > 0 {
					copy(row[lowW:w], st0.hlBand.row(i))
				}
				if r.needHoriz {
					rollingHorizInverse(row, scratch, originX, rev)
				}
			}
			for hi := range r.cntH {
				if hi&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				j := r.baseH + hi
				row := comp.waveH[hi*w : (hi+1)*w]
				if lowW > 0 {
					copy(row[:lowW], st0.lhBand.row(j))
				}
				if highW > 0 {
					copy(row[lowW:w], st0.hhBand.row(j))
				}
				if r.needHoriz {
					rollingHorizInverse(row, scratch, originX, rev)
				}
			}
		}
		return wctx.Err()
	}
	if id < numComps {
		comp := &r.comps[id]
		st0 := &comp.stages[0]
		for ri := range r.cntL {
			if ri&15 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			i := r.baseL + ri
			row := comp.waveL[ri*w : (ri+1)*w]
			if lowW > 0 {
				copy(row[:lowW], comp.getChildRowPreloaded(1, i))
			}
			if highW > 0 {
				copy(row[lowW:w], st0.hlBand.row(i))
			}
			if r.needHoriz {
				rollingHorizInverse(row, scratch, originX, rev)
			}
		}
		return wctx.Err()
	}
	totalH := numComps * r.cntH
	hiN := r.horizActive - numComps
	hiID := id - numComps
	base, rem := totalH/hiN, totalH%hiN
	hStart := hiID*base + min(hiID, rem)
	hEnd := hStart + base
	if hiID < rem {
		hEnd++
	}
	c, hi := hStart/r.cntH, hStart%r.cntH
	for remRows := hEnd - hStart; remRows > 0; {
		take := min(remRows, r.cntH-hi)
		comp := &r.comps[c]
		st0 := &comp.stages[0]
		for k := range take {
			if k&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			hIdx := hi + k
			j := r.baseH + hIdx
			row := comp.waveH[hIdx*w : (hIdx+1)*w]
			if lowW > 0 {
				copy(row[:lowW], st0.lhBand.row(j))
			}
			if highW > 0 {
				copy(row[lowW:w], st0.hhBand.row(j))
			}
			if r.needHoriz {
				rollingHorizInverse(row, scratch, originX, rev)
			}
		}
		remRows -= take
		c++
		hi = 0
	}
	return wctx.Err()
}

// runHorizStage 并发执行顶层行组装（可选）与水平逆小波变换
// 入参: wctx 上下文, id 工作槽索引, start 起始行索引, end 结束行索引
// 返回: error 错误信息
func (r *rollingWaveRunner[T]) runHorizStage(wctx context.Context, id, start, end int) error {
	w, lowW, highW, originX, rev := r.w, r.top0.lowW, r.top0.highW, r.top0.originX, r.rev
	scratch := r.hScratchBuf[id*w : (id+1)*w]
	perComp := r.cntL + r.cntH
	c, idx := start/perComp, start%perComp
	for rem := end - start; rem > 0; {
		take := min(rem, perComp-idx)
		comp := &r.comps[c]
		st0 := &comp.stages[0]
		for k := range take {
			if k&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			ri := idx + k
			var row []T
			if ri < r.cntL {
				row = comp.waveL[ri*w : (ri+1)*w]
				if r.horizAssemble && r.levels == 1 {
					i := r.baseL + ri
					if lowW > 0 {
						copy(row[:lowW], st0.llBand.row(i))
					}
					if highW > 0 {
						copy(row[lowW:w], st0.hlBand.row(i))
					}
				}
			} else {
				hi := ri - r.cntL
				row = comp.waveH[hi*w : (hi+1)*w]
				if r.horizAssemble {
					j := r.baseH + hi
					if lowW > 0 {
						copy(row[:lowW], st0.lhBand.row(j))
					}
					if highW > 0 {
						copy(row[lowW:w], st0.hhBand.row(j))
					}
				}
			}
			if r.needHoriz {
				rollingHorizInverse(row, scratch, originX, rev)
			}
		}
		rem -= take
		c++
		idx = 0
	}
	return wctx.Err()
}

// runStrips97F32 在L1缓存内以64列子条带和8对融合Chunk执行float32 9/7顶层垂直逆小波并直接写出
// 入参: wctx 上下文, id 工作槽索引, start 起始条带索引, end 结束条带索引
// 返回: error 错误信息
func (r *rollingWaveRunner[T]) runStrips97F32(wctx context.Context, id, start, end int) error {
	workerTile := r.oScratchBuf[id*r.oScratchStride : (id+1)*r.oScratchStride]
	oScratch := workerTile[:4*rollingMaxStripWidth]
	numComps := len(r.comps)
	top0 := r.top0
	var state [4][4 * 64]float32
	maxIn := min(min(top0.lowCount, top0.highCount), min(r.baseL+r.cntL, r.baseH+r.cntH))
	for stripIdx := start; stripIdx < end; stripIdx++ {
		if err := wctx.Err(); err != nil {
			return err
		}
		x0 := stripIdx * r.stripW
		cols := min(r.stripW, r.w-x0)
		for sx := x0; sx < x0+cols; sx += 64 {
			scols := min(64, x0+cols-sx)
			cur := r.cursor
			y := r.yStart
			if y < r.yEnd && y&1 != 0 {
				j := y >> 1
				rollingTopComputeO2_97(r.comps, &cur, j, r.baseL, r.baseH, sx, scols, r.w, top0.lowCount, top0.highCount, 0, oScratch)
				var rows [4][]T
				for c := range numComps {
					rows[c] = oScratch[c*rollingMaxStripWidth : c*rollingMaxStripWidth+scols]
				}
				if err := r.emit(y, sx, scols, rows); err != nil {
					return err
				}
				y++
			}
			k := y >> 1
			avail := min((r.yEnd-y)>>1, maxIn-k-2)
			if avail >= 2 && k+2 >= r.baseL && k+2 >= r.baseH {
				rollingTopEnsureE2_97(r.comps, &cur, k, r.baseL, r.baseH, sx, scols, r.w, top0.lowCount, top0.highCount, 0)
				rollingTopEnsureO1_97(r.comps, &cur, k, r.baseL, r.baseH, sx, scols, r.w, top0.lowCount, top0.highCount, 0)
				rollingTopEnsureE1_97(r.comps, &cur, k+1, r.baseL, r.baseH, sx, scols, r.w, top0.highCount, 0)
				rollingTopEnsureO0_97(r.comps, &cur, k+1, r.baseH, sx, scols, r.w)
				s1, s0 := (k+1)&1, k&1
				for c := range numComps {
					copy(state[c][0:scols], rollingF32(r.comps[c].top.o0Buf[s1])[sx:sx+scols])
					copy(state[c][64:64+scols], rollingF32(r.comps[c].top.e1Buf[s1])[sx:sx+scols])
					copy(state[c][128:128+scols], rollingF32(r.comps[c].top.o1Buf[s0])[sx:sx+scols])
					copy(state[c][192:192+scols], rollingF32(r.comps[c].top.e2Buf[s0])[sx:sx+scols])
				}
				for avail > 0 {
					bPairs := min(8, avail)
					loOff := (k+2-r.baseL)*r.w + sx
					hiOff := (k+2-r.baseH)*r.w + sx
					for c := range numComps {
						outC := rollingF32(workerTile[c*16*64 : (c+1)*16*64])
						simdLift97ColInvChunkF32Rolling(outC, 64, rollingF32(r.comps[c].waveL)[loOff:], rollingF32(r.comps[c].waveH)[hiOff:], r.w, &state[c], scols, bPairs)
					}
					for rIdx := range bPairs * 2 {
						var rows [4][]T
						rowOff := rIdx * 64
						for c := range numComps {
							base := c*16*64 + rowOff
							rows[c] = workerTile[base : base+scols]
						}
						if err := r.emit(y+rIdx, sx, scols, rows); err != nil {
							return err
						}
					}
					k += bPairs
					y += bPairs * 2
					avail -= bPairs
				}
				s1, s0 = (k+1)&1, k&1
				for c := range numComps {
					copy(rollingF32(r.comps[c].top.o0Buf[s1])[sx:sx+scols], state[c][0:scols])
					copy(rollingF32(r.comps[c].top.e1Buf[s1])[sx:sx+scols], state[c][64:64+scols])
					copy(rollingF32(r.comps[c].top.o1Buf[s0])[sx:sx+scols], state[c][128:128+scols])
					copy(rollingF32(r.comps[c].top.e2Buf[s0])[sx:sx+scols], state[c][192:192+scols])
				}
				cur.o0Idx[s1], cur.o0Idx[s1^1] = k+1, -1
				cur.e1Idx[s1], cur.e1Idx[s1^1] = k+1, -1
				cur.o1Idx[s0], cur.o1Idx[s0^1] = k, -1
				cur.e2Idx[s0], cur.e2Idx[s0^1] = k, -1
			}
			for ; y < r.yEnd; y++ {
				var rows [4][]T
				if y&1 == 0 {
					i := y >> 1
					rollingTopEnsureE2_97(r.comps, &cur, i, r.baseL, r.baseH, sx, scols, r.w, top0.lowCount, top0.highCount, 0)
					slot := i & 1
					for c := range numComps {
						rows[c] = r.comps[c].top.e2Buf[slot][sx : sx+scols]
					}
				} else {
					j := y >> 1
					rollingTopComputeO2_97(r.comps, &cur, j, r.baseL, r.baseH, sx, scols, r.w, top0.lowCount, top0.highCount, 0, oScratch)
					for c := range numComps {
						rows[c] = oScratch[c*rollingMaxStripWidth : c*rollingMaxStripWidth+scols]
					}
				}
				if err := r.emit(y, sx, scols, rows); err != nil {
					return err
				}
			}
			if stripIdx == 0 && sx == 0 {
				r.nextCursor = cur
			}
		}
	}
	return wctx.Err()
}

// runStrips 并发执行顶层列条带垂直逆小波并在L1缓存内融合写出最终像素或样本
// 入参: wctx 上下文, id 工作槽索引, start 起始条带索引, end 结束条带索引
// 返回: error 错误信息
func (r *rollingWaveRunner[T]) runStrips(wctx context.Context, id, start, end int) error {
	if !r.rev && r.kind == rollingKindF32 && r.top0.evenY == 0 {
		return r.runStrips97F32(wctx, id, start, end)
	}
	oScratch := r.oScratchBuf[id*r.oScratchStride : id*r.oScratchStride+4*rollingMaxStripWidth]
	numComps := len(r.comps)
	top0 := r.top0
	for stripIdx := start; stripIdx < end; stripIdx++ {
		if err := wctx.Err(); err != nil {
			return err
		}
		x0 := stripIdx * r.stripW
		cols := min(r.stripW, r.w-x0)
		cur := r.cursor
		if r.rev {
			for y := r.yStart; y < r.yEnd; y++ {
				var rows [4][]T
				if (y & 1) == top0.evenY {
					i := y >> 1
					rollingTopEnsureE53(r.comps, &cur, i, r.baseL, r.baseH, x0, cols, r.w, top0.highCount, top0.evenY)
					slot := i & 1
					for c := range numComps {
						rows[c] = r.comps[c].top.eBuf[slot][x0 : x0+cols]
					}
				} else {
					j := y >> 1
					rollingTopComputeO53(r.comps, &cur, j, r.baseL, r.baseH, x0, cols, r.w, top0.lowCount, top0.highCount, top0.evenY, oScratch)
					for c := range numComps {
						rows[c] = oScratch[c*rollingMaxStripWidth : c*rollingMaxStripWidth+cols]
					}
				}
				if err := r.emit(y, x0, cols, rows); err != nil {
					return err
				}
			}
		} else {
			for y := r.yStart; y < r.yEnd; y++ {
				var rows [4][]T
				if (y & 1) == top0.evenY {
					i := y >> 1
					rollingTopEnsureE2_97(r.comps, &cur, i, r.baseL, r.baseH, x0, cols, r.w, top0.lowCount, top0.highCount, top0.evenY)
					slot := i & 1
					for c := range numComps {
						rows[c] = r.comps[c].top.e2Buf[slot][x0 : x0+cols]
					}
				} else {
					j := y >> 1
					rollingTopComputeO2_97(r.comps, &cur, j, r.baseL, r.baseH, x0, cols, r.w, top0.lowCount, top0.highCount, top0.evenY, oScratch)
					for c := range numComps {
						rows[c] = oScratch[c*rollingMaxStripWidth : c*rollingMaxStripWidth+cols]
					}
				}
				if err := r.emit(y, x0, cols, rows); err != nil {
					return err
				}
			}
		}
		if stripIdx == 0 {
			r.nextCursor = cur
		}
	}
	return wctx.Err()
}

// decodeRollingBandGroupMulti 合并多个待加载子带组的全部非空码块并在单次工作池调度中并发解码写回槽位
// 入参: ctx Context, source 输入源, comps 分量状态切片, bandPtrs 待加载子带指针列表, compIdx 分量索引列表, groups 组号列表, tasksBuf 复用任务切片指针, workers 并发上限, pool 持久化工作池, taskFn 可选预绑定单任务函数
// 返回: error 错误信息
func decodeRollingBandGroupMulti[T waveletSample](ctx context.Context, source *inputSource, comps []rollingComp[T], bandPtrs []*rollingBand[T], compIdx []uint16, groups []int, tasksBuf *[]rollingBandTask[T], workers int, pool *waveletPool, taskFn func(context.Context, int, *blockScratch, bool) error) error {
	if len(bandPtrs) == 0 {
		return ctx.Err()
	}
	var work decodeWork
	totalBlocks := 0
	for i, band := range bandPtrs {
		g := groups[i]
		slot := band.slotIndex(g)
		slotMinY, slotMaxY := band.groupExtent(g)
		slotH := slotMaxY - slotMinY
		clear(band.slotBuf(slot)[:slotH*band.bandW])
		band.loadedGroup[slot] = g
		band.slotMinY[slot] = slotMinY
		totalBlocks += band.groupOff[g+1] - band.groupOff[g]
	}
	if totalBlocks == 0 {
		return ctx.Err()
	}
	tasks := (*tasksBuf)[:0]
	if cap(tasks) < totalBlocks {
		tasks = make([]rollingBandTask[T], 0, totalBlocks)
	}
	for i, band := range bandPtrs {
		g := groups[i]
		slot := uint8(band.slotIndex(g))
		slotMinY, slotMaxY := band.groupExtent(g)
		slotBounds := image.Rect(band.bounds.Min.X, slotMinY, band.bounds.Max.X, slotMaxY)
		c := compIdx[i]
		for _, blk := range band.blocks[band.groupOff[g]:band.groupOff[g+1]] {
			if err := work.add(source, blk); err != nil {
				*tasksBuf = tasks[:0]
				return err
			}
			tasks = append(tasks, rollingBandTask[T]{
				block:      blk,
				band:       band,
				slotBounds: slotBounds,
				comp:       c,
				slot:       slot,
			})
		}
	}
	*tasksBuf = tasks
	if taskFn != nil {
		return work.runTasksWithPool(ctx, pool, workers, taskFn)
	}
	return work.runTasksWithPool(ctx, pool, workers, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		comp := &comps[task.comp]
		decoded, err := decodePacketBlockWithScratch(wctx, source, task.block, task.band.orientation, comp.style, comp.roi, task.band.precision, scratch, reuseBlock)
		if err != nil {
			return err
		}
		storeRollingBandBlock(decoded, task.block, task.band, task.slot, task.slotBounds, comp.reversible)
		return nil
	})
}

// runRollingWaveletMulti 对同构多分量执行行式滚动窗口多级逆小波并在末级列条带L1缓存内融合写出
// 入参: ctx Context, source 输入源, layouts 同构分量分区, quants 各分量量化参数, precisions 各分量精度, workers 并发上限, pool 持久化工作池, emit L1行片段融合写出回调
// 返回: error 错误信息
func runRollingWaveletMulti[T waveletSample](ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, workers int, pool *waveletPool, emit rollingEmitFunc[T]) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	numComps := len(layouts)
	if numComps == 0 {
		return nil
	}
	for c := range numComps {
		if precisions[c] < 1 || precisions[c] > 62 || (layouts[c].coding.reversible && quants[c].kind != 0) {
			return FormatError("component precision or quantization")
		}
	}
	b0 := layouts[0].bounds
	if b0.Empty() {
		return nil
	}
	w, h := b0.Dx(), b0.Dy()
	levels := layouts[0].coding.levels
	rev := layouts[0].coding.reversible
	elemBytes := sampleElemBytes[T]()
	if _, err := checkedMul(uint64(w), uint64(h), uint64(^uint(0)>>1)/elemBytes); err != nil {
		return err
	}
	topSize := layouts[0].coding.precincts[levels]
	topCbH := min(layouts[0].coding.blockSize.Y, max(1, topSize.Y/2))
	waveOut := chooseRollingWaveRows(numComps, w, h, topCbH, elemBytes)
	maxWaveL := waveOut/2 + 4
	maxWaveH := waveOut/2 + 4
	nWorkers := resolveWorkers(workers)
	if nWorkers > 1 && uint64(numComps)*uint64(w)*uint64(h) < 4096 {
		nWorkers = 1
	}
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	comps := make([]rollingComp[T], numComps)
	defer func() {
		for c := range comps {
			comps[c].release()
		}
	}()
	for c := range numComps {
		if err := comps[c].init(&layouts[c], quants[c], precisions[c], maxWaveL, maxWaveH); err != nil {
			return err
		}
	}
	hScratchBuf := acquireWaveletWork[T](max(1, nWorkers) * w)
	defer releaseWaveletWork(hScratchBuf)
	kind := rollingKindOf[T]()
	top0 := &comps[0].stages[0]
	oScratchStride := 4 * rollingMaxStripWidth
	if !rev && kind == rollingKindF32 && top0.evenY == 0 {
		oScratchStride = max(oScratchStride, numComps*16*64)
	}
	oScratchBuf := acquireWaveletWork[T](max(1, nWorkers) * oScratchStride)
	defer releaseWaveletWork(oScratchBuf)
	var tasksStack [256]rollingBandTask[T]
	tasksBuf := tasksStack[:0]
	if h == 1 {
		var pBands []*rollingBand[T]
		var pComps []uint16
		var pGroups []int
		if top0.evenY == 0 {
			for c := range numComps {
				s0 := &comps[c].stages[0]
				if !s0.hlBand.bounds.Empty() {
					pBands = append(pBands, &s0.hlBand)
					pComps = append(pComps, uint16(c))
					pGroups = append(pGroups, 0)
				}
				if levels == 1 && !s0.llBand.bounds.Empty() {
					pBands = append(pBands, &s0.llBand)
					pComps = append(pComps, uint16(c))
					pGroups = append(pGroups, 0)
				}
			}
			if err := decodeRollingBandGroupMulti(ctx, source, comps, pBands, pComps, pGroups, &tasksBuf, nWorkers, pool, nil); err != nil {
				return err
			}
			for c := range numComps {
				s0 := &comps[c].stages[0]
				row := comps[c].waveL[:w]
				if s0.lowW > 0 {
					if levels == 1 {
						copy(row[:s0.lowW], s0.llBand.row(0))
					} else {
						llRow, err := comps[c].getChildRow(ctx, source, 1, 0, nWorkers, pool)
						if err != nil {
							return err
						}
						copy(row[:s0.lowW], llRow)
					}
				}
				if s0.highW > 0 {
					copy(row[s0.lowW:w], s0.hlBand.row(0))
				}
				rollingHorizInverse(row, hScratchBuf[:w], top0.originX, rev)
			}
			for x0 := 0; x0 < w; x0 += rollingMaxStripWidth {
				cols := min(rollingMaxStripWidth, w-x0)
				var rows [4][]T
				for c := range numComps {
					rows[c] = comps[c].waveL[x0 : x0+cols]
				}
				if err := emit(0, x0, cols, rows); err != nil {
					return err
				}
			}
			return nil
		}
		for c := range numComps {
			s0 := &comps[c].stages[0]
			if !s0.lhBand.bounds.Empty() {
				pBands = append(pBands, &s0.lhBand)
				pComps = append(pComps, uint16(c))
				pGroups = append(pGroups, 0)
			}
			if !s0.hhBand.bounds.Empty() {
				pBands = append(pBands, &s0.hhBand)
				pComps = append(pComps, uint16(c))
				pGroups = append(pGroups, 0)
			}
		}
		if err := decodeRollingBandGroupMulti(ctx, source, comps, pBands, pComps, pGroups, &tasksBuf, nWorkers, pool, nil); err != nil {
			return err
		}
		for c := range numComps {
			s0 := &comps[c].stages[0]
			row := comps[c].waveH[:w]
			if s0.lowW > 0 {
				copy(row[:s0.lowW], s0.lhBand.row(0))
			}
			if s0.highW > 0 {
				copy(row[s0.lowW:w], s0.hhBand.row(0))
			}
			rollingHorizInverse(row, hScratchBuf[:w], top0.originX, rev)
			rollingHalfRow(row, rev)
		}
		for x0 := 0; x0 < w; x0 += rollingMaxStripWidth {
			cols := min(rollingMaxStripWidth, w-x0)
			var rows [4][]T
			for c := range numComps {
				rows[c] = comps[c].waveH[x0 : x0+cols]
			}
			if err := emit(0, x0, cols, rows); err != nil {
				return err
			}
		}
		return nil
	}
	stripW := w
	if w > rollingMinStripWidth {
		rounds := max(1, (w+max(1, nWorkers)*rollingMaxStripWidth-1)/(max(1, nWorkers)*rollingMaxStripWidth))
		targetStrips := rounds * max(1, nWorkers)
		stripW = ((w+targetStrips-1)/targetStrips + 63) &^ 63
		stripW = min(rollingMaxStripWidth, max(rollingMinStripWidth, stripW))
	}
	runner := rollingWaveRunner[T]{
		source:         source,
		comps:          comps,
		hScratchBuf:    hScratchBuf,
		oScratchBuf:    oScratchBuf,
		oScratchStride: oScratchStride,
		tasksBuf:       tasksBuf,
		emit:           emit,
		top0:           top0,
		w:              w,
		levels:         levels,
		rev:            rev,
		kind:           kind,
		needHoriz:      w > 1 || top0.originX&1 != 0,
		stripW:         stripW,
		numStrips:      (w + stripW - 1) / stripW,
	}
	runner.cursor.reset()
	decodeTaskFn := runner.decodeTask
	fastPrepFn := runner.runFastPrep
	horizStageFn := runner.runHorizStage
	stripsFn := runner.runStrips
	nextL, nextH := 0, 0
	var preBandsBuf [64]*rollingBand[T]
	var preCompsBuf [64]uint16
	var preGroupsBuf [64]int
	preBands := preBandsBuf[:0]
	preComps := preCompsBuf[:0]
	preGroups := preGroupsBuf[:0]
	for yStart := 0; yStart < h; {
		if err := ctx.Err(); err != nil {
			return err
		}
		yEnd, needLEnd, needHEnd, fastWave := planRollingWave(comps, yStart, min(h, yStart+waveOut), nextL, nextH, &preBands, &preComps, &preGroups)
		runner.baseL, runner.baseH = nextL, nextH
		runner.cntL, runner.cntH = needLEnd-nextL, needHEnd-nextH
		runner.yStart, runner.yEnd = yStart, yEnd
		if fastWave {
			if len(preBands) > 0 {
				if err := decodeRollingBandGroupMulti(ctx, source, comps, preBands, preComps, preGroups, &runner.tasksBuf, nWorkers, pool, decodeTaskFn); err != nil {
					return err
				}
			}
			totalRows := numComps * (runner.cntL + runner.cntH)
			if totalRows > 0 {
				if levels > 1 && runner.cntL > 0 {
					active := min(nWorkers, numComps)
					if runner.cntH > 0 {
						active = min(nWorkers, numComps+max(1, (numComps*runner.cntH)/8))
					}
					runner.horizActive = active
					dispatchCount := active
					if active <= numComps {
						dispatchCount = numComps
					}
					if err := pool.dispatchPure(ctx, active, dispatchCount, fastPrepFn); err != nil {
						return err
					}
				} else {
					runner.horizAssemble = true
					active := min(nWorkers, max(1, totalRows/4))
					if err := pool.dispatchPure(ctx, active, totalRows, horizStageFn); err != nil {
						return err
					}
				}
			}
		} else {
			if runner.cntL > 0 {
				if err := fillRollingWaveL(ctx, source, comps, runner.baseL, needLEnd, nWorkers, pool, &preBands, &preComps, &preGroups, &runner.tasksBuf, decodeTaskFn); err != nil {
					return err
				}
			}
			if runner.cntH > 0 {
				if err := fillRollingWaveH(ctx, source, comps, runner.baseH, needHEnd, nWorkers, pool, &preBands, &preComps, &preGroups, &runner.tasksBuf, decodeTaskFn); err != nil {
					return err
				}
			}
			totalHoriz := numComps * (runner.cntL + runner.cntH)
			if totalHoriz > 0 && runner.needHoriz {
				runner.horizAssemble = false
				active := min(nWorkers, max(1, totalHoriz/4))
				if err := pool.dispatchPure(ctx, active, totalHoriz, horizStageFn); err != nil {
					return err
				}
			}
		}
		stripActive := min(nWorkers, runner.numStrips, max(1, (yEnd-yStart)*w*numComps/32768))
		if err := pool.dispatchPure(ctx, stripActive, runner.numStrips, stripsFn); err != nil {
			return err
		}
		runner.cursor = runner.nextCursor
		nextL, nextH = needLEnd, needHEnd
		yStart = yEnd
	}
	return nil
}

// rollingStageBand 按子带方向索引返回滚动分解级中对应的子带指针
// 入参: st 分解级指针, which 子带编号（0=HL,1=LH,2=HH,3=LL）
// 返回: *rollingBand[T] 子带指针
func rollingStageBand[T waveletSample](st *rollingStage[T], which uint8) *rollingBand[T] {
	switch which {
	case 0:
		return &st.hlBand
	case 1:
		return &st.lhBand
	case 2:
		return &st.hhBand
	default:
		return &st.llBand
	}
}

// collectRollingBandRange 校验子带区间[lo,end)在双槽容量内并收集所有未装载的码块组，零闭包零分配
// 入参: comps 分量状态切片, stageIdx 分解级索引, which 子带编号, lo 起始逻辑行, end 结束逻辑行, preBands 复用子带列表, preComps 复用分量索引列表, preGroups 复用组号列表
// 返回: bool 是否完全位于槽位容量内
func collectRollingBandRange[T waveletSample](comps []rollingComp[T], stageIdx int, which uint8, lo, end int, preBands *[]*rollingBand[T], preComps *[]uint16, preGroups *[]int) bool {
	if lo >= end {
		return true
	}
	b0 := rollingStageBand(&comps[0].stages[stageIdx], which)
	if b0.bounds.Empty() {
		return true
	}
	g0 := b0.groupOf(lo)
	g1 := b0.groupOf(end - 1)
	if g1-g0 >= b0.slotCount {
		return false
	}
	for g := g0; g <= g1; g++ {
		slot := b0.slotIndex(g)
		if b0.loadedGroup[slot] != g {
			for c := range comps {
				bc := rollingStageBand(&comps[c].stages[stageIdx], which)
				if bc.loadedGroup[slot] != g {
					*preBands = append(*preBands, bc)
					*preComps = append(*preComps, uint16(c))
					*preGroups = append(*preGroups, g)
				}
			}
		}
	}
	return true
}

// planRollingWave 将当前波次结束行对齐至顶层与低级双槽码块组安全边界，并一次性收集全部待合并并发解码子带组
// 入参: comps 分量状态切片, yStart 本波次起始输出行, maxYEnd 最大允许输出行, baseL 当前已消费低频行, baseH 当前已消费高频行, preBands 复用子带列表, preComps 复用分量列表, preGroups 复用组号列表
// 返回: int 实际波次结束行, int 低频终点, int 高频终点, bool 是否满足单次合并预解码快速路径
func planRollingWave[T waveletSample](comps []rollingComp[T], yStart, maxYEnd, baseL, baseH int, preBands *[]*rollingBand[T], preComps *[]uint16, preGroups *[]int) (int, int, int, bool) {
	s0 := &comps[0].stages[0]
	levels := len(comps[0].stages)
	rev := s0.reversible
	yEnd := maxYEnd
	needL, needH := rollingNeedLH(yEnd-1, s0.lowCount, s0.highCount, s0.evenY, rev)
	limL, limH := s0.lowCount, s0.highCount
	if needL > baseL {
		if !s0.hlBand.bounds.Empty() {
			lastG := min(s0.hlBand.numGroups-1, s0.hlBand.groupOf(baseL)+s0.hlBand.slotCount-1)
			_, gMaxY := s0.hlBand.groupExtent(lastG)
			limL = min(limL, gMaxY-s0.hlBand.bounds.Min.Y)
		}
		if levels == 1 && !s0.llBand.bounds.Empty() {
			lastG := min(s0.llBand.numGroups-1, s0.llBand.groupOf(baseL)+s0.llBand.slotCount-1)
			_, gMaxY := s0.llBand.groupExtent(lastG)
			limL = min(limL, gMaxY-s0.llBand.bounds.Min.Y)
		}
	}
	if needH > baseH {
		if !s0.lhBand.bounds.Empty() {
			lastG := min(s0.lhBand.numGroups-1, s0.lhBand.groupOf(baseH)+s0.lhBand.slotCount-1)
			_, gMaxY := s0.lhBand.groupExtent(lastG)
			limH = min(limH, gMaxY-s0.lhBand.bounds.Min.Y)
		}
		if !s0.hhBand.bounds.Empty() {
			lastG := min(s0.hhBand.numGroups-1, s0.hhBand.groupOf(baseH)+s0.hhBand.slotCount-1)
			_, gMaxY := s0.hhBand.groupExtent(lastG)
			limH = min(limH, gMaxY-s0.hhBand.bounds.Min.Y)
		}
	}
	if needL > limL || needH > limH {
		lo, hi := yStart+1, yEnd
		best := yStart
		for lo <= hi {
			mid := (lo + hi) >> 1
			mL, mH := rollingNeedLH(mid-1, s0.lowCount, s0.highCount, s0.evenY, rev)
			if mL <= limL && mH <= limH {
				best = mid
				lo = mid + 1
			} else {
				hi = mid - 1
			}
		}
		if best <= yStart {
			yEnd = yStart + 1
			needL, needH = rollingNeedLH(yEnd-1, s0.lowCount, s0.highCount, s0.evenY, rev)
			return yEnd, needL, needH, false
		}
		yEnd = best
		needL, needH = rollingNeedLH(yEnd-1, s0.lowCount, s0.highCount, s0.evenY, rev)
	}
	*preBands = (*preBands)[:0]
	*preComps = (*preComps)[:0]
	*preGroups = (*preGroups)[:0]
	if levels > 1 && s0.lowW > 0 && needL > baseL {
		if !canPreloadChildStages(comps, baseL, needL, preBands, preComps, preGroups) {
			lo, hi := yStart+1, yEnd-1
			best := yStart
			for lo <= hi {
				mid := (lo + hi) >> 1
				mL, _ := rollingNeedLH(mid-1, s0.lowCount, s0.highCount, s0.evenY, rev)
				*preBands = (*preBands)[:0]
				*preComps = (*preComps)[:0]
				*preGroups = (*preGroups)[:0]
				if mL <= baseL || canPreloadChildStages(comps, baseL, mL, preBands, preComps, preGroups) {
					best = mid
					lo = mid + 1
				} else {
					hi = mid - 1
				}
			}
			if best <= yStart {
				yEnd = yStart + 1
				needL, needH = rollingNeedLH(yEnd-1, s0.lowCount, s0.highCount, s0.evenY, rev)
				return yEnd, needL, needH, false
			}
			yEnd = best
			needL, needH = rollingNeedLH(yEnd-1, s0.lowCount, s0.highCount, s0.evenY, rev)
			*preBands = (*preBands)[:0]
			*preComps = (*preComps)[:0]
			*preGroups = (*preGroups)[:0]
			if needL > baseL && !canPreloadChildStages(comps, baseL, needL, preBands, preComps, preGroups) {
				return yEnd, needL, needH, false
			}
		}
	}
	if needL > baseL {
		if !collectRollingBandRange(comps, 0, 0, baseL, needL, preBands, preComps, preGroups) {
			return yEnd, needL, needH, false
		}
		if levels == 1 && !collectRollingBandRange(comps, 0, 3, baseL, needL, preBands, preComps, preGroups) {
			return yEnd, needL, needH, false
		}
	}
	if needH > baseH {
		if !collectRollingBandRange(comps, 0, 1, baseH, needH, preBands, preComps, preGroups) {
			return yEnd, needL, needH, false
		}
		if !collectRollingBandRange(comps, 0, 2, baseH, needH, preBands, preComps, preGroups) {
			return yEnd, needL, needH, false
		}
	}
	return yEnd, needL, needH, true
}

// fillRollingWaveL 填充本波次全部同构分量的顶层低频输入行（LL1+HL1）并合并预解码码块
// 入参: ctx Context, source 输入源, comps 分量状态切片, baseL 起始低频行, endL 结束低频行, workers 并发上限, pool 持久化工作池, preBands 复用子带列表, preComps 复用分量索引列表, preGroups 复用组号列表, tasksBuf 复用任务切片, taskFn 可选预绑定单任务函数
// 返回: error 错误信息
func fillRollingWaveL[T waveletSample](ctx context.Context, source *inputSource, comps []rollingComp[T], baseL, endL int, workers int, pool *waveletPool, preBands *[]*rollingBand[T], preComps *[]uint16, preGroups *[]int, tasksBuf *[]rollingBandTask[T], taskFn func(context.Context, int, *blockScratch, bool) error) error {
	numComps := len(comps)
	s0 := &comps[0].stages[0]
	w, lowW, highW := s0.w, s0.lowW, s0.highW
	levels := len(comps[0].stages)
	for cur := baseL; cur < endL; {
		segEnd := endL
		if !s0.hlBand.bounds.Empty() {
			lastG := min(s0.hlBand.numGroups-1, s0.hlBand.groupOf(cur)+s0.hlBand.slotCount-1)
			_, gMaxY := s0.hlBand.groupExtent(lastG)
			segEnd = min(segEnd, gMaxY-s0.hlBand.bounds.Min.Y)
		}
		if levels == 1 && !s0.llBand.bounds.Empty() {
			lastG := min(s0.llBand.numGroups-1, s0.llBand.groupOf(cur)+s0.llBand.slotCount-1)
			_, gMaxY := s0.llBand.groupExtent(lastG)
			segEnd = min(segEnd, gMaxY-s0.llBand.bounds.Min.Y)
		}
		*preBands = (*preBands)[:0]
		*preComps = (*preComps)[:0]
		*preGroups = (*preGroups)[:0]
		collectRollingBandRange(comps, 0, 0, cur, segEnd, preBands, preComps, preGroups)
		if levels == 1 {
			collectRollingBandRange(comps, 0, 3, cur, segEnd, preBands, preComps, preGroups)
		}
		childParallel := levels > 1 && lowW > 0
		if childParallel {
			childParallel = canPreloadChildStages(comps, cur, segEnd, preBands, preComps, preGroups)
		}
		if len(*preBands) > 0 {
			if err := decodeRollingBandGroupMulti(ctx, source, comps, *preBands, *preComps, *preGroups, tasksBuf, workers, pool, taskFn); err != nil {
				return err
			}
		}
		if levels == 1 {
			for c := range numComps {
				comp := &comps[c]
				st0 := &comp.stages[0]
				for i := cur; i < segEnd; i++ {
					row := comp.waveL[(i-baseL)*w : (i-baseL+1)*w]
					if lowW > 0 {
						copy(row[:lowW], st0.llBand.row(i))
					}
					if highW > 0 {
						copy(row[lowW:w], st0.hlBand.row(i))
					}
				}
			}
		} else if childParallel && numComps >= 2 && workers >= 2 {
			if err := pool.dispatchPure(ctx, min(workers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
				for c := start; c < end; c++ {
					comp := &comps[c]
					st0 := &comp.stages[0]
					for i := cur; i < segEnd; i++ {
						if err := wctx.Err(); err != nil {
							return err
						}
						row := comp.waveL[(i-baseL)*w : (i-baseL+1)*w]
						if lowW > 0 {
							llRow := comp.getChildRowPreloaded(1, i)
							copy(row[:lowW], llRow)
						}
						if highW > 0 {
							copy(row[lowW:w], st0.hlBand.row(i))
						}
					}
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else {
			for c := range numComps {
				comp := &comps[c]
				st0 := &comp.stages[0]
				for i := cur; i < segEnd; i++ {
					row := comp.waveL[(i-baseL)*w : (i-baseL+1)*w]
					if lowW > 0 {
						llRow, err := comp.getChildRow(ctx, source, 1, i, workers, pool)
						if err != nil {
							return err
						}
						copy(row[:lowW], llRow)
					}
					if highW > 0 {
						copy(row[lowW:w], st0.hlBand.row(i))
					}
				}
			}
		}
		cur = segEnd
	}
	return nil
}

// canPreloadChildStages 逐级正向推算所有低级分解级在本低频段内的新增子带行范围，若全程落在双槽容量内则收集全部待预解码组
// 入参: comps 分量状态切片, cur 本段起始低频行, segEnd 本段结束低频行, preBands 待解码子带列表, preComps 待解码分量索引列表, preGroups 待解码组号列表
// 返回: bool 是否可全部预解码以支持多分量并发推进
func canPreloadChildStages[T waveletSample](comps []rollingComp[T], cur, segEnd int, preBands *[]*rollingBand[T], preComps *[]uint16, preGroups *[]int) bool {
	levels := len(comps[0].stages)
	saved := len(*preBands)
	prevY, endY := cur-1, segEnd-1
	for s := 1; s < levels; s++ {
		if endY < 0 {
			break
		}
		st := &comps[0].stages[s]
		if st.h <= 0 || st.w <= 0 {
			break
		}
		lPrev, hPrev := rollingStageRowNeed(st, prevY)
		lEnd, hEnd := rollingStageRowNeed(st, endY)
		if !collectRollingBandRange(comps, s, 0, lPrev, lEnd, preBands, preComps, preGroups) ||
			!collectRollingBandRange(comps, s, 1, hPrev, hEnd, preBands, preComps, preGroups) ||
			!collectRollingBandRange(comps, s, 2, hPrev, hEnd, preBands, preComps, preGroups) ||
			(s == levels-1 && !collectRollingBandRange(comps, s, 3, lPrev, lEnd, preBands, preComps, preGroups)) {
			*preBands = (*preBands)[:saved]
			*preComps = (*preComps)[:saved]
			*preGroups = (*preGroups)[:saved]
			return false
		}
		if lPrev >= lEnd || st.lowW == 0 {
			break
		}
		prevY, endY = lPrev-1, lEnd-1
	}
	return true
}

// fillRollingWaveH 填充本波次全部同构分量的顶层高频输入行（LH1+HH1）并合并预解码码块
// 入参: ctx Context, source 输入源, comps 分量状态切片, baseH 起始高频行, endH 结束高频行, workers 并发上限, pool 持久化工作池, preBands 复用子带列表, preComps 复用分量索引列表, preGroups 复用组号列表, tasksBuf 复用任务切片, taskFn 可选预绑定单任务函数
// 返回: error 错误信息
func fillRollingWaveH[T waveletSample](ctx context.Context, source *inputSource, comps []rollingComp[T], baseH, endH int, workers int, pool *waveletPool, preBands *[]*rollingBand[T], preComps *[]uint16, preGroups *[]int, tasksBuf *[]rollingBandTask[T], taskFn func(context.Context, int, *blockScratch, bool) error) error {
	numComps := len(comps)
	s0 := &comps[0].stages[0]
	w, lowW, highW := s0.w, s0.lowW, s0.highW
	for cur := baseH; cur < endH; {
		segEnd := endH
		if !s0.lhBand.bounds.Empty() {
			lastG := min(s0.lhBand.numGroups-1, s0.lhBand.groupOf(cur)+s0.lhBand.slotCount-1)
			_, gMaxY := s0.lhBand.groupExtent(lastG)
			segEnd = min(segEnd, gMaxY-s0.lhBand.bounds.Min.Y)
		}
		if !s0.hhBand.bounds.Empty() {
			lastG := min(s0.hhBand.numGroups-1, s0.hhBand.groupOf(cur)+s0.hhBand.slotCount-1)
			_, gMaxY := s0.hhBand.groupExtent(lastG)
			segEnd = min(segEnd, gMaxY-s0.hhBand.bounds.Min.Y)
		}
		*preBands = (*preBands)[:0]
		*preComps = (*preComps)[:0]
		*preGroups = (*preGroups)[:0]
		collectRollingBandRange(comps, 0, 1, cur, segEnd, preBands, preComps, preGroups)
		collectRollingBandRange(comps, 0, 2, cur, segEnd, preBands, preComps, preGroups)
		if len(*preBands) > 0 {
			if err := decodeRollingBandGroupMulti(ctx, source, comps, *preBands, *preComps, *preGroups, tasksBuf, workers, pool, taskFn); err != nil {
				return err
			}
		}
		for c := range numComps {
			comp := &comps[c]
			st0 := &comp.stages[0]
			for j := cur; j < segEnd; j++ {
				row := comp.waveH[(j-baseH)*w : (j-baseH+1)*w]
				if lowW > 0 {
					copy(row[:lowW], st0.lhBand.row(j))
				}
				if highW > 0 {
					copy(row[lowW:w], st0.hhBand.row(j))
				}
			}
		}
		cur = segEnd
	}
	return nil
}

// rollingTopEnsureH53 确保全部同构分量在列条带[x0,x0+cols)内已缓存顶层5/3高频行H(j)
// 入参: comps 分量状态切片, cur 列条带行号游标, j 高频行号, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度
func rollingTopEnsureH53[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, j, baseH, x0, cols, w int) {
	slot := j & 1
	if cur.hIdx[slot] == j {
		return
	}
	off := (j-baseH)*w + x0
	for c := range comps {
		copy(comps[c].top.hBuf[slot][x0:x0+cols], comps[c].waveH[off:off+cols])
	}
	cur.hIdx[slot] = j
}

// rollingTopEnsureE53 确保全部同构分量在列条带[x0,x0+cols)内已计算顶层5/3偶输出行E(i)
// 入参: comps 分量状态切片, cur 列条带行号游标, i 偶行逻辑索引, baseL 波次低频基址, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度, highCount 高频总行数, evenY 奇偶标志
func rollingTopEnsureE53[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, i, baseL, baseH, x0, cols, w, highCount, evenY int) {
	slot := i & 1
	if cur.eIdx[slot] == i {
		return
	}
	hA := max(0, min(highCount-1, i-1+evenY))
	hB := max(0, min(highCount-1, i+evenY))
	rollingTopEnsureH53(comps, cur, hA, baseH, x0, cols, w)
	rollingTopEnsureH53(comps, cur, hB, baseH, x0, cols, w)
	sA, sB := hA&1, hB&1
	off := (i-baseL)*w + x0
	for c := range comps {
		dst := comps[c].top.eBuf[slot][x0 : x0+cols]
		copy(dst, comps[c].waveL[off:off+cols])
		rollingLift53PredictRow(dst, comps[c].top.hBuf[sA][x0:x0+cols], comps[c].top.hBuf[sB][x0:x0+cols])
	}
	cur.eIdx[slot] = i
}

// rollingTopComputeO53 在列条带L1缓冲内计算全部同构分量的顶层5/3奇输出行O(j)
// 入参: comps 分量状态切片, cur 列条带行号游标, j 奇行逻辑索引, baseL 波次低频基址, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度, lowCount 低频总行数, highCount 高频总行数, evenY 奇偶标志, oScratch 工作槽L1输出缓冲
func rollingTopComputeO53[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, j, baseL, baseH, x0, cols, w, lowCount, highCount, evenY int, oScratch []T) {
	eA := max(0, min(lowCount-1, j-evenY))
	eB := max(0, min(lowCount-1, j+1-evenY))
	rollingTopEnsureE53(comps, cur, eA, baseL, baseH, x0, cols, w, highCount, evenY)
	rollingTopEnsureE53(comps, cur, eB, baseL, baseH, x0, cols, w, highCount, evenY)
	rollingTopEnsureH53(comps, cur, j, baseH, x0, cols, w)
	sA, sB, sH := eA&1, eB&1, j&1
	for c := range comps {
		dst := oScratch[c*rollingMaxStripWidth : c*rollingMaxStripWidth+cols]
		rollingLift53UpdateOutRow(dst, comps[c].top.hBuf[sH][x0:x0+cols], comps[c].top.eBuf[sA][x0:x0+cols], comps[c].top.eBuf[sB][x0:x0+cols])
	}
}

// rollingTopEnsureO0_97 确保全部同构分量在列条带[x0,x0+cols)内已缩放顶层9/7高频行O0(j)
// 入参: comps 分量状态切片, cur 列条带行号游标, j 高频行号, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度
func rollingTopEnsureO0_97[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, j, baseH, x0, cols, w int) {
	slot := j & 1
	if cur.o0Idx[slot] == j {
		return
	}
	off := (j-baseH)*w + x0
	for c := range comps {
		rollingScaleCopy97Row(comps[c].top.o0Buf[slot][x0:x0+cols], comps[c].waveH[off:off+cols], false)
	}
	cur.o0Idx[slot] = j
}

// rollingTopEnsureE1_97 确保全部同构分量在列条带[x0,x0+cols)内已计算顶层9/7第一阶段偶行E1(i)
// 入参: comps 分量状态切片, cur 列条带行号游标, i 偶行索引, baseL 波次低频基址, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度, highCount 高频总行数, evenY 奇偶标志
func rollingTopEnsureE1_97[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, i, baseL, baseH, x0, cols, w, highCount, evenY int) {
	slot := i & 1
	if cur.e1Idx[slot] == i {
		return
	}
	hA := max(0, min(highCount-1, i-1+evenY))
	hB := max(0, min(highCount-1, i+evenY))
	rollingTopEnsureO0_97(comps, cur, hA, baseH, x0, cols, w)
	rollingTopEnsureO0_97(comps, cur, hB, baseH, x0, cols, w)
	sA, sB := hA&1, hB&1
	off := (i-baseL)*w + x0
	for c := range comps {
		dst := comps[c].top.e1Buf[slot][x0 : x0+cols]
		rollingScaleCopy97Row(dst, comps[c].waveL[off:off+cols], true)
		rollingLift97Row(dst, comps[c].top.o0Buf[sA][x0:x0+cols], comps[c].top.o0Buf[sB][x0:x0+cols], -liftDelta32, -liftDelta)
	}
	cur.e1Idx[slot] = i
}

// rollingTopEnsureO1_97 确保全部同构分量在列条带[x0,x0+cols)内已计算顶层9/7第二阶段奇行O1(j)
// 入参: comps 分量状态切片, cur 列条带行号游标, j 奇行索引, baseL 波次低频基址, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度, lowCount 低频总行数, highCount 高频总行数, evenY 奇偶标志
func rollingTopEnsureO1_97[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, j, baseL, baseH, x0, cols, w, lowCount, highCount, evenY int) {
	slot := j & 1
	if cur.o1Idx[slot] == j {
		return
	}
	eA := max(0, min(lowCount-1, j-evenY))
	eB := max(0, min(lowCount-1, j+1-evenY))
	rollingTopEnsureE1_97(comps, cur, eA, baseL, baseH, x0, cols, w, highCount, evenY)
	rollingTopEnsureE1_97(comps, cur, eB, baseL, baseH, x0, cols, w, highCount, evenY)
	rollingTopEnsureO0_97(comps, cur, j, baseH, x0, cols, w)
	sA, sB, sO := eA&1, eB&1, j&1
	for c := range comps {
		rollingLift97OutRow(comps[c].top.o1Buf[slot][x0:x0+cols], comps[c].top.o0Buf[sO][x0:x0+cols], comps[c].top.e1Buf[sA][x0:x0+cols], comps[c].top.e1Buf[sB][x0:x0+cols], -liftGamma32, -liftGamma)
	}
	cur.o1Idx[slot] = j
}

// rollingTopEnsureE2_97 确保全部同构分量在列条带[x0,x0+cols)内已计算顶层9/7最终偶输出行E2(i)
// 入参: comps 分量状态切片, cur 列条带行号游标, i 偶行索引, baseL 波次低频基址, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度, lowCount 低频总行数, highCount 高频总行数, evenY 奇偶标志
func rollingTopEnsureE2_97[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, i, baseL, baseH, x0, cols, w, lowCount, highCount, evenY int) {
	slot := i & 1
	if cur.e2Idx[slot] == i {
		return
	}
	hA := max(0, min(highCount-1, i-1+evenY))
	hB := max(0, min(highCount-1, i+evenY))
	rollingTopEnsureO1_97(comps, cur, hA, baseL, baseH, x0, cols, w, lowCount, highCount, evenY)
	rollingTopEnsureO1_97(comps, cur, hB, baseL, baseH, x0, cols, w, lowCount, highCount, evenY)
	rollingTopEnsureE1_97(comps, cur, i, baseL, baseH, x0, cols, w, highCount, evenY)
	sA, sB, sE := hA&1, hB&1, i&1
	for c := range comps {
		rollingLift97OutRow(comps[c].top.e2Buf[slot][x0:x0+cols], comps[c].top.e1Buf[sE][x0:x0+cols], comps[c].top.o1Buf[sA][x0:x0+cols], comps[c].top.o1Buf[sB][x0:x0+cols], -liftBeta32, -liftBeta)
	}
	cur.e2Idx[slot] = i
}

// rollingTopComputeO2_97 在列条带L1缓冲内计算全部同构分量的顶层9/7最终奇输出行O2(j)
// 入参: comps 分量状态切片, cur 列条带行号游标, j 奇行索引, baseL 波次低频基址, baseH 波次高频基址, x0 起始列, cols 列数, w 整行宽度, lowCount 低频总行数, highCount 高频总行数, evenY 奇偶标志, oScratch 工作槽L1输出缓冲
func rollingTopComputeO2_97[T waveletSample](comps []rollingComp[T], cur *rollingTopCursor, j, baseL, baseH, x0, cols, w, lowCount, highCount, evenY int, oScratch []T) {
	eA := max(0, min(lowCount-1, j-evenY))
	eB := max(0, min(lowCount-1, j+1-evenY))
	rollingTopEnsureE2_97(comps, cur, eA, baseL, baseH, x0, cols, w, lowCount, highCount, evenY)
	rollingTopEnsureE2_97(comps, cur, eB, baseL, baseH, x0, cols, w, lowCount, highCount, evenY)
	rollingTopEnsureO1_97(comps, cur, j, baseL, baseH, x0, cols, w, lowCount, highCount, evenY)
	sA, sB, sO := eA&1, eB&1, j&1
	for c := range comps {
		dst := oScratch[c*rollingMaxStripWidth : c*rollingMaxStripWidth+cols]
		rollingLift97OutRow(dst, comps[c].top.o1Buf[sO][x0:x0+cols], comps[c].top.e2Buf[sA][x0:x0+cols], comps[c].top.e2Buf[sB][x0:x0+cols], -liftAlpha32, -liftAlpha)
	}
}

// reconstructRollingToRaster 对同构多分量执行行式滚动窗口逆DWT并融合分量逆变换直写Raster分量平面
// 入参: ctx Context, source 输入源, layouts 同构分量分区, quants 各分量量化参数, precisions 各分量精度, targets 目标分量切片, mct 是否启用分量变换, useCompact 是否32位样本, workers 并发上限, pool 持久化工作池
// 返回: error 错误信息
func reconstructRollingToRaster(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, targets []Component, mct, useCompact bool, workers int, pool *waveletPool) error {
	if layouts[0].coding.reversible {
		if useCompact {
			return reconstructRollingToRasterTyped[int32](ctx, source, layouts, quants, precisions, targets, mct, true, workers, pool)
		}
		return reconstructRollingToRasterTyped[int64](ctx, source, layouts, quants, precisions, targets, mct, true, workers, pool)
	}
	if useCompact {
		return reconstructRollingToRasterTyped[float32](ctx, source, layouts, quants, precisions, targets, mct, false, workers, pool)
	}
	return reconstructRollingToRasterTyped[float64](ctx, source, layouts, quants, precisions, targets, mct, false, workers, pool)
}

// reconstructRollingToRasterTyped 泛型执行行式滚动窗口逆DWT并将L1列条带融合MCT直写Raster分量
// 入参: ctx Context, source 输入源, layouts 同构分量分区, quants 各分量量化参数, precisions 各分量精度, targets 目标分量切片, mct 是否启用分量变换, reversible 是否可逆变换, workers 并发上限, pool 持久化工作池
// 返回: error 错误信息
func reconstructRollingToRasterTyped[T waveletSample](ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, targets []Component, mct, reversible bool, workers int, pool *waveletPool) error {
	count := len(layouts)
	tileBounds := layouts[0].bounds
	var metas [4]rollingRasterCompMeta
	for c := range count {
		comp := &targets[c]
		lo, hi := sampleRange(comp.info)
		offset := int64(0)
		if !comp.info.Signed {
			offset = int64(1) << (comp.info.Precision - 1)
		}
		bias32 := int32(-lo)
		bias64 := -lo
		metas[c] = rollingRasterCompMeta{
			comp:   comp,
			bounds: tileBounds.Intersect(comp.storage),
			offset: offset,
			loAdj:  lo - offset,
			hiAdj:  hi - offset,
			lo32:   int32(lo - offset),
			hi32:   int32(hi - offset),
			off32:  int32(offset),
			fLo32:  float32(lo),
			fHi32:  float32(hi),
			fOff32: float32(offset),
			fBias:  float32(bias32),
			bias32: bias32,
			fLo64:  float64(lo),
			fHi64:  float64(hi),
			fOff64: float64(offset),
			fBias6: float64(bias64),
			bias64: bias64,
		}
	}
	kind := rollingKindOf[T]()
	fuseMCTU8 := false
	if mct && count >= 3 {
		c0, c1, c2 := metas[0].comp, metas[1].comp, metas[2].comp
		if c0.width == 1 && c1.width == 1 && c2.width == 1 &&
			c0.info.Precision == c1.info.Precision && c0.info.Precision == c2.info.Precision &&
			c0.info.Signed == c1.info.Signed && c0.info.Signed == c2.info.Signed &&
			c0.storage == c1.storage && c0.storage == c2.storage &&
			(kind == rollingKindI32 || kind == rollingKindF32) {
			fuseMCTU8 = true
		}
	}
	emit := func(y, x0, cols int, rows [4][]T) error {
		absY := tileBounds.Min.Y + y
		absX0 := tileBounds.Min.X + x0
		absX1 := absX0 + cols
		startComp := 0
		if mct && count >= 3 {
			if fuseMCTU8 {
				b := metas[0].bounds
				if absY >= b.Min.Y && absY < b.Max.Y {
					cx0 := max(absX0, b.Min.X)
					cx1 := min(absX1, b.Max.X)
					if cx0 < cx1 {
						loOff := cx0 - absX0
						n := cx1 - cx0
						dstOff := (absY-metas[0].comp.storage.Min.Y)*metas[0].comp.storage.Dx() + (cx0 - metas[0].comp.storage.Min.X)
						c0, c1, c2 := metas[0].comp, metas[1].comp, metas[2].comp
						if reversible {
							r0 := rollingI32(rows[0])[loOff : loOff+n]
							r1 := rollingI32(rows[1])[loOff : loOff+n]
							r2 := rollingI32(rows[2])[loOff : loOff+n]
							simdRCTStoreU8(c0.data[dstOff:dstOff+n], c1.data[dstOff:dstOff+n], c2.data[dstOff:dstOff+n], r0, r1, r2, metas[0].lo32, metas[0].hi32, metas[0].off32)
						} else {
							r0 := rollingF32(rows[0])[loOff : loOff+n]
							r1 := rollingF32(rows[1])[loOff : loOff+n]
							r2 := rollingF32(rows[2])[loOff : loOff+n]
							simdICTStoreU8(c0.data[dstOff:dstOff+n], c1.data[dstOff:dstOff+n], c2.data[dstOff:dstOff+n], r0, r1, r2, metas[0].fLo32, metas[0].fHi32, metas[0].fOff32, metas[0].fBias, metas[0].bias32)
						}
					}
				}
				startComp = 3
			} else {
				var tmp [3][rollingMaxStripWidth]T
				copy(tmp[0][:cols], rows[0][:cols])
				copy(tmp[1][:cols], rows[1][:cols])
				copy(tmp[2][:cols], rows[2][:cols])
				switch kind {
				case rollingKindI32:
					simdRCTInverseI32(rollingI32(tmp[0][:cols]), rollingI32(tmp[1][:cols]), rollingI32(tmp[2][:cols]))
				case rollingKindI64:
					if !simdRCTInverseI64(rollingI64(tmp[0][:cols]), rollingI64(tmp[1][:cols]), rollingI64(tmp[2][:cols])) {
						return FormatError("component transform arithmetic range")
					}
				case rollingKindF32:
					simdICTInverseF32(rollingF32(tmp[0][:cols]), rollingF32(tmp[1][:cols]), rollingF32(tmp[2][:cols]))
				default:
					simdICTInverseF64(rollingF64(tmp[0][:cols]), rollingF64(tmp[1][:cols]), rollingF64(tmp[2][:cols]))
				}
				for c := range 3 {
					storeRollingRasterSpan(&metas[c], absY, absX0, absX1, tmp[c][:cols], kind)
				}
				startComp = 3
			}
		}
		for c := startComp; c < count; c++ {
			storeRollingRasterSpan(&metas[c], absY, absX0, absX1, rows[c][:cols], kind)
		}
		return nil
	}
	return runRollingWaveletMulti[T](ctx, source, layouts, quants, precisions, workers, pool, emit)
}

// storeRollingRasterSpan 将单分量L1行片段裁剪并偏移写入目标Raster分量存储
// 入参: meta 分量写出参数, absY 行绝对纵坐标, absX0 起始绝对横坐标, absX1 结束绝对横坐标, src 样本切片, kind 样本类型枚举
func storeRollingRasterSpan[T waveletSample](meta *rollingRasterCompMeta, absY, absX0, absX1 int, src []T, kind uint8) {
	b := meta.bounds
	if absY < b.Min.Y || absY >= b.Max.Y {
		return
	}
	cx0 := max(absX0, b.Min.X)
	cx1 := min(absX1, b.Max.X)
	if cx0 >= cx1 {
		return
	}
	loOff := cx0 - absX0
	n := cx1 - cx0
	comp := meta.comp
	dstStride := comp.storage.Dx()
	xShiftDst := cx0 - comp.storage.Min.X
	yShiftDst := absY - comp.storage.Min.Y
	switch kind {
	case rollingKindI32:
		span := rollingI32(src)[loOff : loOff+n]
		if comp.width == 1 {
			dstOff := yShiftDst*dstStride + xShiftDst
			simdStoreComponentI32ToU8(comp.data[dstOff:dstOff+n], span, meta.lo32, meta.hi32, meta.off32)
			return
		}
		if comp.width == 2 {
			dstOff := (yShiftDst*dstStride + xShiftDst) * 2
			simdStoreComponentI32ToU16(comp.data[dstOff:dstOff+n*2], span, meta.lo32, meta.hi32, meta.off32)
			return
		}
		for i, v := range span {
			val := max(meta.loAdj, min(meta.hiAdj, int64(v))) + meta.offset
			comp.setSample(cx0+i, absY, val)
		}
	case rollingKindI64:
		span := rollingI64(src)[loOff : loOff+n]
		if comp.width == 1 {
			dstOff := yShiftDst*dstStride + xShiftDst
			dstRow := comp.data[dstOff : dstOff+n]
			_ = dstRow[n-1]
			for i, v := range span {
				if v < meta.loAdj {
					v = meta.loAdj
				} else if v > meta.hiAdj {
					v = meta.hiAdj
				}
				dstRow[i] = byte(v + meta.offset)
			}
			return
		}
		if comp.width == 2 {
			dstOff := (yShiftDst*dstStride + xShiftDst) * 2
			dstRow := comp.data[dstOff : dstOff+n*2]
			_ = dstRow[n*2-1]
			for i, v := range span {
				if v < meta.loAdj {
					v = meta.loAdj
				} else if v > meta.hiAdj {
					v = meta.hiAdj
				}
				binary.LittleEndian.PutUint16(dstRow[i*2:], uint16(v+meta.offset))
			}
			return
		}
		for i, v := range span {
			val := max(meta.loAdj, min(meta.hiAdj, v)) + meta.offset
			comp.setSample(cx0+i, absY, val)
		}
	case rollingKindF32:
		span := rollingF32(src)[loOff : loOff+n]
		if comp.width == 1 {
			dstOff := yShiftDst*dstStride + xShiftDst
			simdStoreComponentF32ToU8(comp.data[dstOff:dstOff+n], span, meta.fLo32, meta.fHi32, meta.fOff32, meta.fBias, meta.bias32)
			return
		}
		if comp.width == 2 {
			dstOff := (yShiftDst*dstStride + xShiftDst) * 2
			simdStoreComponentF32ToU16(comp.data[dstOff:dstOff+n*2], span, meta.fLo32, meta.fHi32, meta.fOff32, meta.fBias, meta.bias32)
			return
		}
		for i, v := range span {
			val := v + meta.fOff32
			if val < meta.fLo32 {
				val = meta.fLo32
			} else if val > meta.fHi32 {
				val = meta.fHi32
			}
			comp.setSample(cx0+i, absY, int64(int32(val+meta.fBias+0.5)-meta.bias32))
		}
	default:
		span := rollingF64(src)[loOff : loOff+n]
		if comp.width == 1 {
			dstOff := yShiftDst*dstStride + xShiftDst
			dstRow := comp.data[dstOff : dstOff+n]
			_ = dstRow[n-1]
			for i, v := range span {
				val := v + meta.fOff64
				if val < meta.fLo64 {
					val = meta.fLo64
				} else if val > meta.fHi64 {
					val = meta.fHi64
				}
				dstRow[i] = byte(int64(val+meta.fBias6+0.5) - meta.bias64)
			}
			return
		}
		if comp.width == 2 {
			dstOff := (yShiftDst*dstStride + xShiftDst) * 2
			dstRow := comp.data[dstOff : dstOff+n*2]
			_ = dstRow[n*2-1]
			for i, v := range span {
				val := v + meta.fOff64
				if val < meta.fLo64 {
					val = meta.fLo64
				} else if val > meta.fHi64 {
					val = meta.fHi64
				}
				binary.LittleEndian.PutUint16(dstRow[i*2:], uint16(int64(val+meta.fBias6+0.5)-meta.bias64))
			}
			return
		}
		for i, v := range span {
			val := v + meta.fOff64
			if val < meta.fLo64 {
				val = meta.fLo64
			} else if val > meta.fHi64 {
				val = meta.fHi64
			}
			comp.setSample(cx0+i, absY, int64(val+meta.fBias6+0.5)-meta.bias64)
		}
	}
}

// reconstructRollingToDirect 对同构多分量执行行式滚动窗口逆DWT并单趟融合色彩变换与像素打包直出标准图像
// 入参: ctx Context, source 输入源, layouts 同构分量分区, quants 各分量量化参数, precisions 各分量精度, target 直写目标, mct 是否启用分量变换, useCompact 是否32位样本, workers 并发上限, pool 持久化工作池
// 返回: error 错误信息
func reconstructRollingToDirect(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, target *directDisplayTarget, mct, useCompact bool, workers int, pool *waveletPool) error {
	if layouts[0].coding.reversible {
		if useCompact {
			return reconstructRollingToDirectTyped[int32](ctx, source, layouts, quants, precisions[:len(layouts)], target, mct, true, workers, pool)
		}
		return reconstructRollingToDirectTyped[int64](ctx, source, layouts, quants, precisions[:len(layouts)], target, mct, true, workers, pool)
	}
	if useCompact {
		return reconstructRollingToDirectTyped[float32](ctx, source, layouts, quants, precisions[:len(layouts)], target, mct, false, workers, pool)
	}
	return reconstructRollingToDirectTyped[float64](ctx, source, layouts, quants, precisions[:len(layouts)], target, mct, false, workers, pool)
}

// reconstructRollingToDirectTyped 泛型执行行式滚动窗口逆DWT并将L1列条带单趟融合直写标准图像缓冲
// 入参: ctx 上下文, source 输入源, layouts 同构分量分区, quants 各分量量化参数, precisions 各分量精度, target 直写目标, mct 是否启用分量变换, reversible 是否可逆变换, workers 并发上限, pool 持久化工作池
// 返回: error 错误信息
func reconstructRollingToDirectTyped[T waveletSample](ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, target *directDisplayTarget, mct, reversible bool, workers int, pool *waveletPool) error {
	count := len(layouts)
	tileBounds := layouts[0].bounds
	grid := target.grid
	bounds := tileBounds.Intersect(grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	space := target.plan.space
	icc := target.plan.icc
	hasAlpha := target.plan.alpha >= 0 && count == 2
	premul := target.plan.premultiplied
	wide := target.plan.wide
	bpp := target.plan.bytesPerPixel
	kind := rollingKindOf[T]()
	var iccMat [9]float64
	var p0, p1, p2, pa uint8
	var inv0, inv1, inv2 float64
	var grayLUT8 []byte
	var grayLUT16 []uint16
	var lutA []uint16
	if icc != nil {
		p0 = target.plan.precisions[0]
		inv0 = 1.0 / float64(int64(1)<<p0-1)
		pa = target.plan.alphaPrec
		lutA = target.scaleLUTs[3]
		if target.plan.count == 1 {
			grayLUT8, grayLUT16 = makeICCGrayLUT(icc, p0, wide)
		} else {
			p1, p2 = target.plan.precisions[1], target.plan.precisions[2]
			inv1 = 1.0 / float64(int64(1)<<p1-1)
			inv2 = 1.0 / float64(int64(1)<<p2-1)
			iccMat = [9]float64{
				icc.matrix[0][0], icc.matrix[0][1], icc.matrix[0][2],
				icc.matrix[1][0], icc.matrix[1][1], icc.matrix[1][2],
				icc.matrix[2][0], icc.matrix[2][1], icc.matrix[2][2],
			}
		}
	}
	emit := func(y, x0, cols int, rows [4][]T) error {
		absY := tileBounds.Min.Y + y
		if absY < bounds.Min.Y || absY >= bounds.Max.Y {
			return nil
		}
		absX0 := tileBounds.Min.X + x0
		absX1 := absX0 + cols
		cx0 := max(absX0, bounds.Min.X)
		cx1 := min(absX1, bounds.Max.X)
		if cx0 >= cx1 {
			return nil
		}
		loOff := cx0 - absX0
		n := cx1 - cx0
		dstY := absY - grid.Min.Y
		dstX := cx0 - grid.Min.X
		if icc != nil {
			dstOff := dstY*target.stride + dstX*bpp
			dstRow := target.pix[dstOff : dstOff+n*bpp]
			if target.plan.count == 1 {
				rollingEmitICCGray(dstRow, rows, loOff, n, target.plan.alpha >= 0, wide, p0, pa, icc, inv0, grayLUT8, grayLUT16, lutA, kind)
				return nil
			}
			return rollingEmitICCRGB(dstRow, rows, loOff, n, count == 4, mct, wide, p0, p1, p2, pa, icc, &iccMat, inv0, inv1, inv2, lutA, kind)
		}
		switch space {
		case ColorGray:
			if !hasAlpha {
				dstOff := dstY*target.stride + dstX
				rollingSpanToU8(target.pix[dstOff:dstOff+n], rows[0][loOff:loOff+n], kind)
				return nil
			}
			var gBuf, aBuf [rollingMaxStripWidth]byte
			rollingSpanToU8(gBuf[:n], rows[0][loOff:loOff+n], kind)
			rollingSpanToU8(aBuf[:n], rows[1][loOff:loOff+n], kind)
			dstOff := dstY*target.stride + dstX*4
			out := target.pix[dstOff : dstOff+n*4]
			_ = out[n*4-1]
			i := 0
			if premul {
				for ; i+2 <= n; i += 2 {
					a0, a1 := aBuf[i], aBuf[i+1]
					g0, g1 := min(gBuf[i], a0), min(gBuf[i+1], a1)
					p0 := uint64(g0)*0x00010101 | uint64(a0)<<24
					p1 := uint64(g1)*0x00010101 | uint64(a1)<<24
					binary.LittleEndian.PutUint64(out[i*4:], p0|p1<<32)
				}
				if i < n {
					a0 := aBuf[i]
					binary.LittleEndian.PutUint32(out[i*4:], uint32(min(gBuf[i], a0))*0x00010101|uint32(a0)<<24)
				}
				return nil
			}
			for ; i+2 <= n; i += 2 {
				p0 := uint64(gBuf[i])*0x00010101 | uint64(aBuf[i])<<24
				p1 := uint64(gBuf[i+1])*0x00010101 | uint64(aBuf[i+1])<<24
				binary.LittleEndian.PutUint64(out[i*4:], p0|p1<<32)
			}
			if i < n {
				binary.LittleEndian.PutUint32(out[i*4:], uint32(gBuf[i])*0x00010101|uint32(aBuf[i])<<24)
			}
			return nil
		case ColorSRGB:
			dstOff := dstY*target.stride + dstX*4
			dstRow := target.pix[dstOff : dstOff+n*4]
			if mct {
				return rollingEmitSRGBMCT(dstRow, rows, loOff, n, count == 4, premul, kind)
			}
			rollingEmitSRGBDirect(dstRow, rows, loOff, n, count == 4, premul, kind)
			return nil
		case ColorSYCC:
			dstOff := dstY*target.stride + dstX*4
			dstRow := target.pix[dstOff : dstOff+n*4]
			var yBuf, cbBuf, crBuf, aBuf [rollingMaxStripWidth]byte
			if mct {
				if err := rollingEmitMCTToU8(yBuf[:n], cbBuf[:n], crBuf[:n], rows, loOff, n, kind); err != nil {
					return err
				}
			} else {
				rollingSpanToU8(yBuf[:n], rows[0][loOff:loOff+n], kind)
				rollingSpanToU8(cbBuf[:n], rows[1][loOff:loOff+n], kind)
				rollingSpanToU8(crBuf[:n], rows[2][loOff:loOff+n], kind)
			}
			if count == 4 {
				rollingSpanToU8(aBuf[:n], rows[3][loOff:loOff+n], kind)
				simdSYCC444ToRGBA(dstRow, yBuf[:n], cbBuf[:n], crBuf[:n], aBuf[:n])
				return nil
			}
			simdSYCC444ToRGBAOpaque(dstRow, yBuf[:n], cbBuf[:n], crBuf[:n])
			return nil
		}
		return nil
	}
	return runRollingWaveletMulti[T](ctx, source, layouts, quants, precisions, workers, pool, emit)
}

// rollingSpanToU16Direct 将单分量L1行片段直接裁剪偏移为无符号uint16数组，零字节中转
// 入参: dst 目标uint16切片, src 样本切片, prec 通道精度, kind 样本类型枚举
func rollingSpanToU16Direct[T waveletSample](dst []uint16, src []T, prec uint8, kind uint8) {
	n := len(src)
	if n == 0 {
		return
	}
	offset := int64(1) << (prec - 1)
	maxVal := int64(1)<<prec - 1
	loAdj, hiAdj := -offset, maxVal-offset
	_ = dst[n-1]
	switch kind {
	case rollingKindI32:
		s := rollingI32(src)
		lo32, hi32, off32 := int32(loAdj), int32(hiAdj), int32(offset)
		for i, v := range s {
			if v < lo32 {
				v = lo32
			} else if v > hi32 {
				v = hi32
			}
			dst[i] = uint16(v + off32)
		}
	case rollingKindF32:
		s := rollingF32(src)
		fHi, fOff := float32(maxVal), float32(offset)
		for i, v := range s {
			val := v + fOff
			if val <= 0 {
				dst[i] = 0
			} else if val >= fHi {
				dst[i] = uint16(maxVal)
			} else {
				dst[i] = uint16(int32(val + 0.5))
			}
		}
	case rollingKindI64:
		s := rollingI64(src)
		for i, v := range s {
			if v < loAdj {
				v = loAdj
			} else if v > hiAdj {
				v = hiAdj
			}
			dst[i] = uint16(v + offset)
		}
	default:
		s := rollingF64(src)
		fHi, fOff := float64(maxVal), float64(offset)
		for i, v := range s {
			val := v + fOff
			if val <= 0 {
				dst[i] = 0
			} else if val >= fHi {
				dst[i] = uint16(maxVal)
			} else {
				dst[i] = uint16(int64(val + 0.5))
			}
		}
	}
}

// rollingLookupICC 将单分量L1行片段直接映射为线性ICC强度
// 入参: dst 目标float64切片, src 样本切片, prec 通道精度, lut 可选输入查表, curve 曲线参数, inv 归一化倒数, kind 样本类型枚举
func rollingLookupICC[T waveletSample](dst []float64, src []T, prec uint8, lut []float64, curve iccCurve, inv float64, kind uint8) {
	switch kind {
	case rollingKindI32:
		iccLookupFromI32(dst, rollingI32(src), prec, lut, curve, inv)
	case rollingKindF32:
		iccLookupFromF32(dst, rollingF32(src), prec, lut, curve, inv)
	case rollingKindI64:
		iccLookupFromI64(dst, rollingI64(src), prec, lut, curve, inv)
	default:
		iccLookupFromF64(dst, rollingF64(src), prec, lut, curve, inv)
	}
}

// rollingEmitICCGray 在L1列条带内单趟执行灰度ICC转换并直写Gray/Gray16/NRGBA/NRGBA64目标行
// 入参: dstRow 目标像素行, rows 多分量样本行, loOff 起始偏移, n 像素数, hasAlpha 是否含Alpha分量, wide 是否16位输出, p0 灰度精度, pa Alpha精度, icc ICC转换参数, inv0 灰度倒数, grayLUT8 8位端到端查表, grayLUT16 16位端到端查表, lutA Alpha缩放查表, kind 样本类型枚举
func rollingEmitICCGray[T waveletSample](dstRow []byte, rows [4][]T, loOff, n int, hasAlpha, wide bool, p0, pa uint8, icc *iccTransform, inv0 float64, grayLUT8 []byte, grayLUT16 []uint16, lutA []uint16, kind uint8) {
	var gBuf, aBuf [rollingMaxStripWidth]uint16
	rollingSpanToU16Direct(gBuf[:n], rows[0][loOff:loOff+n], p0, kind)
	if hasAlpha {
		rollingSpanToU16Direct(aBuf[:n], rows[1][loOff:loOff+n], pa, kind)
	}
	lut0, curve0 := icc.input[0], icc.curves[0]
	if !hasAlpha {
		if !wide {
			_ = dstRow[n-1]
			if grayLUT8 != nil {
				for i := range n {
					dstRow[i] = grayLUT8[gBuf[i]]
				}
				return
			}
			for i := range n {
				v0 := int(gBuf[i])
				var lin float64
				if len(lut0) > 0 {
					lin = lut0[min(v0, len(lut0)-1)]
				} else {
					lin = curve0.value(float64(v0) * inv0)
				}
				dstRow[i] = byte(quantizeSRGB8(lin))
			}
			return
		}
		_ = dstRow[n*2-1]
		if grayLUT16 != nil {
			for i := range n {
				binary.BigEndian.PutUint16(dstRow[i*2:], grayLUT16[gBuf[i]])
			}
			return
		}
		for i := range n {
			v0 := int(gBuf[i])
			var lin float64
			if len(lut0) > 0 {
				lin = lut0[min(v0, len(lut0)-1)]
			} else {
				lin = curve0.value(float64(v0) * inv0)
			}
			binary.BigEndian.PutUint16(dstRow[i*2:], uint16(srgbTransferQuant(lin, 65535)))
		}
		return
	}
	if !wide {
		_ = dstRow[n*4-1]
		alphaScale := int64(1)<<pa - 1
		for i := range n {
			var q uint32
			if grayLUT8 != nil {
				q = uint32(grayLUT8[gBuf[i]])
			} else {
				v0 := int(gBuf[i])
				var lin float64
				if len(lut0) > 0 {
					lin = lut0[min(v0, len(lut0)-1)]
				} else {
					lin = curve0.value(float64(v0) * inv0)
				}
				q = quantizeSRGB8(lin)
			}
			a := int64(aBuf[i])
			if alphaScale != 255 {
				a = (a*255 + alphaScale/2) / alphaScale
			}
			binary.LittleEndian.PutUint32(dstRow[i*4:], q*0x00010101|uint32(a)<<24)
		}
		return
	}
	_ = dstRow[n*8-1]
	for i := range n {
		var g16 uint16
		if grayLUT16 != nil {
			g16 = grayLUT16[gBuf[i]]
		} else {
			v0 := int(gBuf[i])
			var lin float64
			if len(lut0) > 0 {
				lin = lut0[min(v0, len(lut0)-1)]
			} else {
				lin = curve0.value(float64(v0) * inv0)
			}
			g16 = uint16(srgbTransferQuant(lin, 65535))
		}
		off := i * 8
		binary.BigEndian.PutUint16(dstRow[off:], g16)
		binary.BigEndian.PutUint16(dstRow[off+2:], g16)
		binary.BigEndian.PutUint16(dstRow[off+4:], g16)
		binary.BigEndian.PutUint16(dstRow[off+6:], scaleU16Prec(aBuf[i], pa, lutA))
	}
}

// rollingEmitICCRGB 在L1列条带内单趟执行可选MCT、矩阵+TRC ICC转换与批量sRGB量化直写RGBA/RGBA64/NRGBA/NRGBA64目标行
// 入参: dstRow 目标像素行, rows 多分量样本行, loOff 起始偏移, n 像素数, hasAlpha 是否含Alpha分量, mct 是否启用分量变换, wide 是否16位输出, p0 R精度, p1 G精度, p2 B精度, pa Alpha精度, icc ICC转换参数, mat 3x3转换矩阵, inv0 R倒数, inv1 G倒数, inv2 B倒数, lutA Alpha缩放查表, kind 样本类型枚举
// 返回: error 错误信息
func rollingEmitICCRGB[T waveletSample](dstRow []byte, rows [4][]T, loOff, n int, hasAlpha, mct, wide bool, p0, p1, p2, pa uint8, icc *iccTransform, mat *[9]float64, inv0, inv1, inv2 float64, lutA []uint16, kind uint8) error {
	bpp := 4
	if wide {
		bpp = 8
	}
	if p0 == 8 && p1 == 8 && p2 == 8 && len(icc.input[0]) >= 256 && len(icc.input[1]) >= 256 && len(icc.input[2]) >= 256 {
		var rU8, gU8, bU8 [64]byte
		var inR, inG, inB, outR, outG, outB [64]float64
		var aBuf [64]uint16
		lut0 := (*[256]float64)(icc.input[0])
		lut1 := (*[256]float64)(icc.input[1])
		lut2 := (*[256]float64)(icc.input[2])
		for x := 0; x < n; x += 64 {
			m := min(64, n-x)
			off := loOff + x
			if mct {
				if err := rollingEmitMCTToU8(rU8[:m], gU8[:m], bU8[:m], rows, off, m, kind); err != nil {
					return err
				}
			} else {
				rollingSpanToU8(rU8[:m], rows[0][off:off+m], kind)
				rollingSpanToU8(gU8[:m], rows[1][off:off+m], kind)
				rollingSpanToU8(bU8[:m], rows[2][off:off+m], kind)
			}
			i := 0
			for ; i+4 <= m; i += 4 {
				inR[i], inR[i+1], inR[i+2], inR[i+3] = lut0[rU8[i]], lut0[rU8[i+1]], lut0[rU8[i+2]], lut0[rU8[i+3]]
				inG[i], inG[i+1], inG[i+2], inG[i+3] = lut1[gU8[i]], lut1[gU8[i+1]], lut1[gU8[i+2]], lut1[gU8[i+3]]
				inB[i], inB[i+1], inB[i+2], inB[i+3] = lut2[bU8[i]], lut2[bU8[i+1]], lut2[bU8[i+2]], lut2[bU8[i+3]]
			}
			for ; i < m; i++ {
				inR[i] = lut0[rU8[i]]
				inG[i] = lut1[gU8[i]]
				inB[i] = lut2[bU8[i]]
			}
			simdICCMatrix3x3F64(outR[:m], outG[:m], outB[:m], inR[:m], inG[:m], inB[:m], mat)
			out := dstRow[x*bpp : (x+m)*bpp]
			if !wide {
				if !hasAlpha {
					quantizeSRGBChunk255(out, outR[:m], outG[:m], outB[:m])
					continue
				}
				rollingSpanToU16Direct(aBuf[:m], rows[3][off:off+m], pa, kind)
				quantizeSRGBChunk255Alpha(out, outR[:m], outG[:m], outB[:m], aBuf[:m], pa)
				continue
			}
			if !hasAlpha {
				quantizeSRGBChunk65535(out, outR[:m], outG[:m], outB[:m])
				continue
			}
			rollingSpanToU16Direct(aBuf[:m], rows[3][off:off+m], pa, kind)
			quantizeSRGBChunk65535Alpha(out, outR[:m], outG[:m], outB[:m], aBuf[:m], pa, lutA)
		}
		return nil
	}
	var inR, inG, inB, outR, outG, outB [64]float64
	var aBuf [64]uint16
	for x := 0; x < n; x += 64 {
		m := min(64, n-x)
		off := loOff + x
		if mct {
			switch kind {
			case rollingKindI32:
				var b0, b1, b2 [64]int32
				copy(b0[:m], rollingI32(rows[0])[off:off+m])
				copy(b1[:m], rollingI32(rows[1])[off:off+m])
				copy(b2[:m], rollingI32(rows[2])[off:off+m])
				simdRCTInverseI32(b0[:m], b1[:m], b2[:m])
				iccLookupFromI32(inR[:m], b0[:m], p0, icc.input[0], icc.curves[0], inv0)
				iccLookupFromI32(inG[:m], b1[:m], p1, icc.input[1], icc.curves[1], inv1)
				iccLookupFromI32(inB[:m], b2[:m], p2, icc.input[2], icc.curves[2], inv2)
			case rollingKindF32:
				var b0, b1, b2 [64]float32
				copy(b0[:m], rollingF32(rows[0])[off:off+m])
				copy(b1[:m], rollingF32(rows[1])[off:off+m])
				copy(b2[:m], rollingF32(rows[2])[off:off+m])
				simdICTInverseF32(b0[:m], b1[:m], b2[:m])
				iccLookupFromF32(inR[:m], b0[:m], p0, icc.input[0], icc.curves[0], inv0)
				iccLookupFromF32(inG[:m], b1[:m], p1, icc.input[1], icc.curves[1], inv1)
				iccLookupFromF32(inB[:m], b2[:m], p2, icc.input[2], icc.curves[2], inv2)
			case rollingKindI64:
				var b0, b1, b2 [64]int64
				copy(b0[:m], rollingI64(rows[0])[off:off+m])
				copy(b1[:m], rollingI64(rows[1])[off:off+m])
				copy(b2[:m], rollingI64(rows[2])[off:off+m])
				if !simdRCTInverseI64(b0[:m], b1[:m], b2[:m]) {
					return FormatError("component transform arithmetic range")
				}
				iccLookupFromI64(inR[:m], b0[:m], p0, icc.input[0], icc.curves[0], inv0)
				iccLookupFromI64(inG[:m], b1[:m], p1, icc.input[1], icc.curves[1], inv1)
				iccLookupFromI64(inB[:m], b2[:m], p2, icc.input[2], icc.curves[2], inv2)
			default:
				var b0, b1, b2 [64]float64
				copy(b0[:m], rollingF64(rows[0])[off:off+m])
				copy(b1[:m], rollingF64(rows[1])[off:off+m])
				copy(b2[:m], rollingF64(rows[2])[off:off+m])
				simdICTInverseF64(b0[:m], b1[:m], b2[:m])
				iccLookupFromF64(inR[:m], b0[:m], p0, icc.input[0], icc.curves[0], inv0)
				iccLookupFromF64(inG[:m], b1[:m], p1, icc.input[1], icc.curves[1], inv1)
				iccLookupFromF64(inB[:m], b2[:m], p2, icc.input[2], icc.curves[2], inv2)
			}
		} else {
			rollingLookupICC(inR[:m], rows[0][off:off+m], p0, icc.input[0], icc.curves[0], inv0, kind)
			rollingLookupICC(inG[:m], rows[1][off:off+m], p1, icc.input[1], icc.curves[1], inv1, kind)
			rollingLookupICC(inB[:m], rows[2][off:off+m], p2, icc.input[2], icc.curves[2], inv2, kind)
		}
		simdICCMatrix3x3F64(outR[:m], outG[:m], outB[:m], inR[:m], inG[:m], inB[:m], mat)
		out := dstRow[x*bpp : (x+m)*bpp]
		if !wide {
			if !hasAlpha {
				quantizeSRGBChunk255(out, outR[:m], outG[:m], outB[:m])
				continue
			}
			rollingSpanToU16Direct(aBuf[:m], rows[3][off:off+m], pa, kind)
			quantizeSRGBChunk255Alpha(out, outR[:m], outG[:m], outB[:m], aBuf[:m], pa)
			continue
		}
		if !hasAlpha {
			quantizeSRGBChunk65535(out, outR[:m], outG[:m], outB[:m])
			continue
		}
		rollingSpanToU16Direct(aBuf[:m], rows[3][off:off+m], pa, kind)
		quantizeSRGBChunk65535Alpha(out, outR[:m], outG[:m], outB[:m], aBuf[:m], pa, lutA)
	}
	return nil
}

// rollingSpanToU8 将单分量L1行片段裁剪偏移为8位无符号字节
// 入参: dst 目标字节切片, src 样本切片, kind 样本类型枚举
func rollingSpanToU8[T waveletSample](dst []byte, src []T, kind uint8) {
	n := len(src)
	if n == 0 {
		return
	}
	switch kind {
	case rollingKindI32:
		simdStoreComponentI32ToU8(dst, rollingI32(src), -128, 127, 128)
	case rollingKindF32:
		simdStoreComponentF32ToU8(dst, rollingF32(src), 0, 255, 128, 0, 0)
	case rollingKindI64:
		s := rollingI64(src)
		_ = dst[n-1]
		for i, v := range s {
			dst[i] = clampSample8I64(v)
		}
	default:
		s := rollingF64(src)
		_ = dst[n-1]
		for i, v := range s {
			dst[i] = clampSample8F64(v)
		}
	}
}

// rollingEmitSRGBMCT 在L1行片段上单趟融合RCT/ICT逆变换并打包写入8位RGBA/NRGBA目标行
// 入参: dstRow 目标像素行字节, rows 多分量样本行, loOff 起始偏移, n 像素数, hasAlpha 是否含Alpha分量, premultiplied 是否预乘模式, kind 样本类型枚举
// 返回: error 错误信息
func rollingEmitSRGBMCT[T waveletSample](dstRow []byte, rows [4][]T, loOff, n int, hasAlpha, premultiplied bool, kind uint8) error {
	premul := hasAlpha && premultiplied
	switch kind {
	case rollingKindI32:
		y := rollingI32(rows[0])[loOff : loOff+n]
		cb := rollingI32(rows[1])[loOff : loOff+n]
		cr := rollingI32(rows[2])[loOff : loOff+n]
		if hasAlpha {
			simdRCTPackI32ToRGBA(dstRow, y, cb, cr, rollingI32(rows[3])[loOff:loOff+n])
			if premul {
				clampPremultipliedRGBA8(dstRow)
			}
			return nil
		}
		simdRCTPackI32ToRGBAOpaque(dstRow, y, cb, cr)
		return nil
	case rollingKindI64:
		_ = dstRow[n*4-1]
		yRow := rollingI64(rows[0])[loOff : loOff+n]
		cbRow := rollingI64(rows[1])[loOff : loOff+n]
		crRow := rollingI64(rows[2])[loOff : loOff+n]
		_ = cbRow[n-1]
		_ = crRow[n-1]
		if hasAlpha {
			aRow := rollingI64(rows[3])[loOff : loOff+n]
			_ = aRow[n-1]
			for i, a := range yRow {
				b, c := cbRow[i], crRow[i]
				if a < -rctI64Range || a > rctI64Range || b < -rctI64Range || b > rctI64Range || c < -rctI64Range || c > rctI64Range {
					return FormatError("component transform arithmetic range")
				}
				g := a - ((b + c) >> 2)
				rv, gv, bv, av := clampSample8I64(c+g), clampSample8I64(g), clampSample8I64(b+g), clampSample8I64(aRow[i])
				if premul {
					rv, gv, bv = min(rv, av), min(gv, av), min(bv, av)
				}
				p := uint32(rv) | uint32(gv)<<8 | uint32(bv)<<16 | uint32(av)<<24
				binary.LittleEndian.PutUint32(dstRow[i*4:], p)
			}
			return nil
		}
		for i, a := range yRow {
			b, c := cbRow[i], crRow[i]
			if a < -rctI64Range || a > rctI64Range || b < -rctI64Range || b > rctI64Range || c < -rctI64Range || c > rctI64Range {
				return FormatError("component transform arithmetic range")
			}
			g := a - ((b + c) >> 2)
			p := uint32(clampSample8I64(c+g)) | uint32(clampSample8I64(g))<<8 | uint32(clampSample8I64(b+g))<<16 | 0xff000000
			binary.LittleEndian.PutUint32(dstRow[i*4:], p)
		}
		return nil
	case rollingKindF32:
		y := rollingF32(rows[0])[loOff : loOff+n]
		cb := rollingF32(rows[1])[loOff : loOff+n]
		cr := rollingF32(rows[2])[loOff : loOff+n]
		if hasAlpha {
			simdICTPackF32ToRGBA(dstRow, y, cb, cr, rollingF32(rows[3])[loOff:loOff+n])
			if premul {
				clampPremultipliedRGBA8(dstRow)
			}
			return nil
		}
		simdICTPackF32ToRGBAOpaque(dstRow, y, cb, cr)
		return nil
	default:
		_ = dstRow[n*4-1]
		yRow := rollingF64(rows[0])[loOff : loOff+n]
		cbRow := rollingF64(rows[1])[loOff : loOff+n]
		crRow := rollingF64(rows[2])[loOff : loOff+n]
		_ = cbRow[n-1]
		_ = crRow[n-1]
		if hasAlpha {
			aRow := rollingF64(rows[3])[loOff : loOff+n]
			_ = aRow[n-1]
			for i, a := range yRow {
				b, c := cbRow[i], crRow[i]
				r := a + float64(ictCrR64*c)
				g := (a - float64(ictCbG64*b)) - float64(ictCrG64*c)
				bl := a + float64(ictCbB64*b)
				rv, gv, bv, av := clampSample8F64(r), clampSample8F64(g), clampSample8F64(bl), clampSample8F64(aRow[i])
				if premul {
					rv, gv, bv = min(rv, av), min(gv, av), min(bv, av)
				}
				p := uint32(rv) | uint32(gv)<<8 | uint32(bv)<<16 | uint32(av)<<24
				binary.LittleEndian.PutUint32(dstRow[i*4:], p)
			}
			return nil
		}
		for i, a := range yRow {
			b, c := cbRow[i], crRow[i]
			r := a + float64(ictCrR64*c)
			g := (a - float64(ictCbG64*b)) - float64(ictCrG64*c)
			bl := a + float64(ictCbB64*b)
			p := uint32(clampSample8F64(r)) | uint32(clampSample8F64(g))<<8 | uint32(clampSample8F64(bl))<<16 | 0xff000000
			binary.LittleEndian.PutUint32(dstRow[i*4:], p)
		}
		return nil
	}
}

// rollingEmitSRGBDirect 在L1行片段上将无MCT的3或4分量打包写入8位RGBA/NRGBA目标行
// 入参: dstRow 目标像素行字节, rows 多分量样本行, loOff 起始偏移, n 像素数, hasAlpha 是否含Alpha分量, premultiplied 是否预乘模式, kind 样本类型枚举
func rollingEmitSRGBDirect[T waveletSample](dstRow []byte, rows [4][]T, loOff, n int, hasAlpha, premultiplied bool, kind uint8) {
	premul := hasAlpha && premultiplied
	switch kind {
	case rollingKindI32:
		r := rollingI32(rows[0])[loOff : loOff+n]
		g := rollingI32(rows[1])[loOff : loOff+n]
		b := rollingI32(rows[2])[loOff : loOff+n]
		if hasAlpha {
			simdPackRGBAI32ToRGBA(dstRow, r, g, b, rollingI32(rows[3])[loOff:loOff+n])
			if premul {
				clampPremultipliedRGBA8(dstRow)
			}
			return
		}
		simdPackRGBI32ToRGBAOpaque(dstRow, r, g, b)
	case rollingKindF32:
		r := rollingF32(rows[0])[loOff : loOff+n]
		g := rollingF32(rows[1])[loOff : loOff+n]
		b := rollingF32(rows[2])[loOff : loOff+n]
		if hasAlpha {
			simdPackRGBAF32ToRGBA(dstRow, r, g, b, rollingF32(rows[3])[loOff:loOff+n])
			if premul {
				clampPremultipliedRGBA8(dstRow)
			}
			return
		}
		simdPackRGBF32ToRGBAOpaque(dstRow, r, g, b)
	case rollingKindI64:
		_ = dstRow[n*4-1]
		rRow := rollingI64(rows[0])[loOff : loOff+n]
		gRow := rollingI64(rows[1])[loOff : loOff+n]
		bRow := rollingI64(rows[2])[loOff : loOff+n]
		_ = gRow[n-1]
		_ = bRow[n-1]
		if hasAlpha {
			aRow := rollingI64(rows[3])[loOff : loOff+n]
			_ = aRow[n-1]
			for i, rv := range rRow {
				r8, g8, b8, a8 := clampSample8I64(rv), clampSample8I64(gRow[i]), clampSample8I64(bRow[i]), clampSample8I64(aRow[i])
				if premul {
					r8, g8, b8 = min(r8, a8), min(g8, a8), min(b8, a8)
				}
				p := uint32(r8) | uint32(g8)<<8 | uint32(b8)<<16 | uint32(a8)<<24
				binary.LittleEndian.PutUint32(dstRow[i*4:], p)
			}
			return
		}
		for i, rv := range rRow {
			p := uint32(clampSample8I64(rv)) | uint32(clampSample8I64(gRow[i]))<<8 | uint32(clampSample8I64(bRow[i]))<<16 | 0xff000000
			binary.LittleEndian.PutUint32(dstRow[i*4:], p)
		}
	default:
		_ = dstRow[n*4-1]
		rRow := rollingF64(rows[0])[loOff : loOff+n]
		gRow := rollingF64(rows[1])[loOff : loOff+n]
		bRow := rollingF64(rows[2])[loOff : loOff+n]
		_ = gRow[n-1]
		_ = bRow[n-1]
		if hasAlpha {
			aRow := rollingF64(rows[3])[loOff : loOff+n]
			_ = aRow[n-1]
			for i, rv := range rRow {
				r8, g8, b8, a8 := clampSample8F64(rv), clampSample8F64(gRow[i]), clampSample8F64(bRow[i]), clampSample8F64(aRow[i])
				if premul {
					r8, g8, b8 = min(r8, a8), min(g8, a8), min(b8, a8)
				}
				p := uint32(r8) | uint32(g8)<<8 | uint32(b8)<<16 | uint32(a8)<<24
				binary.LittleEndian.PutUint32(dstRow[i*4:], p)
			}
			return
		}
		for i, rv := range rRow {
			p := uint32(clampSample8F64(rv)) | uint32(clampSample8F64(gRow[i]))<<8 | uint32(clampSample8F64(bRow[i]))<<16 | 0xff000000
			binary.LittleEndian.PutUint32(dstRow[i*4:], p)
		}
	}
}

// rollingEmitMCTToU8 在L1行片段上执行RCT/ICT逆变换并输出三个8位字节缓冲供sYCC转换消费
// 入参: d0 第0分量字节目标, d1 第1分量字节目标, d2 第2分量字节目标, rows 多分量样本行, loOff 起始偏移, n 像素数, kind 样本类型枚举
// 返回: error 错误信息
func rollingEmitMCTToU8[T waveletSample](d0, d1, d2 []byte, rows [4][]T, loOff, n int, kind uint8) error {
	switch kind {
	case rollingKindI32:
		simdRCTStoreU8(d0, d1, d2, rollingI32(rows[0])[loOff:loOff+n], rollingI32(rows[1])[loOff:loOff+n], rollingI32(rows[2])[loOff:loOff+n], -128, 127, 128)
		return nil
	case rollingKindI64:
		p0 := rollingI64(rows[0])[loOff : loOff+n]
		p1 := rollingI64(rows[1])[loOff : loOff+n]
		p2 := rollingI64(rows[2])[loOff : loOff+n]
		for i := range n {
			a, b, c := p0[i], p1[i], p2[i]
			if a < -rctI64Range || a > rctI64Range || b < -rctI64Range || b > rctI64Range || c < -rctI64Range || c > rctI64Range {
				return FormatError("component transform arithmetic range")
			}
			g := a - ((b + c) >> 2)
			d0[i] = clampSample8I64(c + g)
			d1[i] = clampSample8I64(g)
			d2[i] = clampSample8I64(b + g)
		}
		return nil
	case rollingKindF32:
		simdICTStoreU8(d0, d1, d2, rollingF32(rows[0])[loOff:loOff+n], rollingF32(rows[1])[loOff:loOff+n], rollingF32(rows[2])[loOff:loOff+n], 0, 255, 128, 0, 0)
		return nil
	default:
		p0 := rollingF64(rows[0])[loOff : loOff+n]
		p1 := rollingF64(rows[1])[loOff : loOff+n]
		p2 := rollingF64(rows[2])[loOff : loOff+n]
		for i := range n {
			a, b, c := p0[i], p1[i], p2[i]
			d0[i] = clampSample8F64(a + float64(ictCrR64*c))
			d1[i] = clampSample8F64((a - float64(ictCbG64*b)) - float64(ictCrG64*c))
			d2[i] = clampSample8F64(a + float64(ictCbB64*b))
		}
		return nil
	}
}

// groupOf 计算子带逻辑行所属码块行带组号
// 入参: y 子带逻辑行号
// 返回: int 组号
func (b *rollingBand[T]) groupOf(y int) int {
	return ((b.bounds.Min.Y + y) >> b.cbHShift) - b.baseBy
}

// slotIndex 返回码块组对应的双槽槽位编号
// 入参: g 组号
// 返回: int 槽位编号（0或1）
func (b *rollingBand[T]) slotIndex(g int) int {
	if b.slotCount <= 1 {
		return 0
	}
	return g & 1
}

// slotBuf 返回指定槽位对应的子带样本切片
// 入参: slot 槽位编号
// 返回: []T 槽位样本切片
func (b *rollingBand[T]) slotBuf(slot int) []T {
	off := slot * b.slotStride
	return b.slot[off : off+b.slotStride]
}

// groupExtent 返回指定码块行带组对应的子带绝对纵坐标区间[minY,maxY)
// 入参: g 组号
// 返回: int 起始纵坐标, int 结束纵坐标
func (b *rollingBand[T]) groupExtent(g int) (int, int) {
	by := b.baseBy + g
	minY := max(b.bounds.Min.Y, by*b.cbH)
	maxY := min(b.bounds.Max.Y, (by+1)*b.cbH)
	return minY, maxY
}

// row 返回已装载槽位内对应子带逻辑行的样本切片
// 入参: y 子带逻辑行号
// 返回: []T 行样本切片
func (b *rollingBand[T]) row(y int) []T {
	absY := b.bounds.Min.Y + y
	slot := 0
	if b.slotCount > 1 {
		slot = ((absY >> b.cbHShift) - b.baseBy) & 1
	}
	off := slot*b.slotStride + (absY-b.slotMinY[slot])*b.bandW
	return b.slot[off : off+b.bandW]
}

// reset 将顶层列条带垂直滚动游标重置为未缓存状态
func (c *rollingTopCursor) reset() {
	c.hIdx = [2]int{-1, -1}
	c.eIdx = [2]int{-1, -1}
	c.o0Idx = [2]int{-1, -1}
	c.e1Idx = [2]int{-1, -1}
	c.o1Idx = [2]int{-1, -1}
	c.e2Idx = [2]int{-1, -1}
}

// init 初始化单分量的全部滚动分解级、子带单槽及顶层波次工作缓冲，整块Slab单次借用消除碎片分配
// 入参: layout 分量分区, quant 量化参数, precision 分量精度, maxWaveL 顶层低频波次最大行数, maxWaveH 顶层高频波次最大行数
// 返回: error 错误信息
func (rc *rollingComp[T]) init(layout *componentLayout, quant quantization, precision uint8, maxWaveL, maxWaveH int) error {
	levels := layout.coding.levels
	rc.layout = *layout
	rc.style = layout.coding.style
	rc.roi = layout.roi
	rc.reversible = layout.coding.reversible
	rc.stages = make([]rollingStage[T], levels)
	stageRows := 9
	topRows := 8
	if rc.reversible {
		stageRows = 5
		topRows = 4
	}
	totalSlabElems := 0
	totalGroupOffs := 0
	totalBlocks := 0
	for s := range levels {
		resLevel := levels - s
		sb := reduceBounds(layout.bounds, s)
		w, h := sb.Dx(), sb.Dy()
		evenX := sb.Min.X & 1
		evenY := sb.Min.Y & 1
		lowW := (w + 1 - evenX) / 2
		lowCount := (h + 1 - evenY) / 2
		st := &rc.stages[s]
		st.bounds = sb
		st.w = w
		st.h = h
		st.originX = sb.Min.X
		st.originY = sb.Min.Y
		st.evenY = evenY
		st.lowW = lowW
		st.highW = w - lowW
		st.lowCount = lowCount
		st.highCount = h - lowCount
		st.reversible = rc.reversible
		st.hIdx = [2]int{-1, -1}
		st.eIdx = [2]int{-1, -1}
		st.oIdx = -1
		st.o0Idx = [2]int{-1, -1}
		st.e1Idx = [2]int{-1, -1}
		st.o1Idx = [2]int{-1, -1}
		st.e2Idx = [2]int{-1, -1}
		st.o2Idx = -1
		var offLen, blkLen int
		var err error
		if st.hlBand, offLen, blkLen, err = prepareRollingBand[T](layout, quant, precision, resLevel, bandHL); err != nil {
			return err
		}
		totalGroupOffs += offLen
		totalBlocks += blkLen
		totalSlabElems += st.hlBand.slotCount * st.hlBand.slotStride
		if st.lhBand, offLen, blkLen, err = prepareRollingBand[T](layout, quant, precision, resLevel, bandLH); err != nil {
			return err
		}
		totalGroupOffs += offLen
		totalBlocks += blkLen
		totalSlabElems += st.lhBand.slotCount * st.lhBand.slotStride
		if st.hhBand, offLen, blkLen, err = prepareRollingBand[T](layout, quant, precision, resLevel, bandHH); err != nil {
			return err
		}
		totalGroupOffs += offLen
		totalBlocks += blkLen
		totalSlabElems += st.hhBand.slotCount * st.hhBand.slotStride
		if s == levels-1 {
			if st.llBand, offLen, blkLen, err = prepareRollingBand[T](layout, quant, precision, 0, bandLL); err != nil {
				return err
			}
			totalGroupOffs += offLen
			totalBlocks += blkLen
			totalSlabElems += st.llBand.slotCount * st.llBand.slotStride
		}
		if s > 0 && w > 0 {
			totalSlabElems += stageRows * w
		}
	}
	w0 := rc.stages[0].w
	totalSlabElems += (topRows + maxWaveL + maxWaveH) * w0
	if levels > 1 && rc.stages[1].w > 0 {
		totalSlabElems += rc.stages[1].w
	}
	if totalSlabElems > 0 {
		rc.slab = acquireWaveletWork[T](totalSlabElems)
	}
	if totalGroupOffs > 0 {
		rc.bandGroupOff = make([]int, totalGroupOffs)
	}
	if totalBlocks > 0 {
		rc.bandBlocks = make([]*packetBlock, totalBlocks)
	}
	slabPos, offPos, blkPos := 0, 0, 0
	var cursorBuf []int
	bindBand := func(rb *rollingBand[T], resLevel int) {
		if rb.bounds.Empty() {
			return
		}
		offLen := rb.numGroups + 1
		slotLen := rb.slotCount * rb.slotStride
		used := fillRollingBand(rb, layout, resLevel, rc.bandGroupOff[offPos:offPos+offLen], rc.bandBlocks[blkPos:], rc.slab[slabPos:slabPos+slotLen], &cursorBuf)
		offPos += offLen
		blkPos += used
		slabPos += slotLen
	}
	for s := range levels {
		resLevel := levels - s
		st := &rc.stages[s]
		bindBand(&st.hlBand, resLevel)
		bindBand(&st.lhBand, resLevel)
		bindBand(&st.hhBand, resLevel)
		if s == levels-1 {
			bindBand(&st.llBand, 0)
		}
		if s > 0 && st.w > 0 {
			w := st.w
			st.buf = rc.slab[slabPos : slabPos+stageRows*w]
			slabPos += stageRows * w
			if rc.reversible {
				st.hBuf[0] = st.buf[0:w]
				st.hBuf[1] = st.buf[w : 2*w]
				st.eBuf[0] = st.buf[2*w : 3*w]
				st.eBuf[1] = st.buf[3*w : 4*w]
				st.oBuf = st.buf[4*w : 5*w]
			} else {
				st.o0Buf[0] = st.buf[0:w]
				st.o0Buf[1] = st.buf[w : 2*w]
				st.e1Buf[0] = st.buf[2*w : 3*w]
				st.e1Buf[1] = st.buf[3*w : 4*w]
				st.o1Buf[0] = st.buf[4*w : 5*w]
				st.o1Buf[1] = st.buf[5*w : 6*w]
				st.e2Buf[0] = st.buf[6*w : 7*w]
				st.e2Buf[1] = st.buf[7*w : 8*w]
				st.o2Buf = st.buf[8*w : 9*w]
			}
		}
	}
	for s := 0; s+1 < levels; s++ {
		rc.stages[s].child = &rc.stages[s+1]
	}
	rc.top.buf = rc.slab[slabPos : slabPos+topRows*w0]
	slabPos += topRows * w0
	if rc.reversible {
		rc.top.hBuf[0] = rc.top.buf[0:w0]
		rc.top.hBuf[1] = rc.top.buf[w0 : 2*w0]
		rc.top.eBuf[0] = rc.top.buf[2*w0 : 3*w0]
		rc.top.eBuf[1] = rc.top.buf[3*w0 : 4*w0]
	} else {
		rc.top.o0Buf[0] = rc.top.buf[0:w0]
		rc.top.o0Buf[1] = rc.top.buf[w0 : 2*w0]
		rc.top.e1Buf[0] = rc.top.buf[2*w0 : 3*w0]
		rc.top.e1Buf[1] = rc.top.buf[3*w0 : 4*w0]
		rc.top.o1Buf[0] = rc.top.buf[4*w0 : 5*w0]
		rc.top.o1Buf[1] = rc.top.buf[5*w0 : 6*w0]
		rc.top.e2Buf[0] = rc.top.buf[6*w0 : 7*w0]
		rc.top.e2Buf[1] = rc.top.buf[7*w0 : 8*w0]
	}
	rc.waveL = rc.slab[slabPos : slabPos+maxWaveL*w0]
	slabPos += maxWaveL * w0
	rc.waveH = rc.slab[slabPos : slabPos+maxWaveH*w0]
	slabPos += maxWaveH * w0
	if levels > 1 && rc.stages[1].w > 0 {
		rc.lowScratch = rc.slab[slabPos : slabPos+rc.stages[1].w]
	}
	return nil
}

// release 归还单分量整块工作Slab至分桶池
func (rc *rollingComp[T]) release() {
	releaseWaveletWork(rc.slab)
	rc.slab = nil
	rc.bandGroupOff = nil
	rc.bandBlocks = nil
}

// ensureBandRow 确保单分量某子带逻辑行所在码块组已装载至对应槽位缓冲
// 入参: ctx Context, source 输入源, band 目标子带, y 子带逻辑行号, workers 并发上限, pool 持久化工作池
// 返回: []T 行样本切片, error 错误信息
func (rc *rollingComp[T]) ensureBandRow(ctx context.Context, source *inputSource, band *rollingBand[T], y int, workers int, pool *waveletPool) ([]T, error) {
	if band.bounds.Empty() {
		return nil, nil
	}
	g := band.groupOf(y)
	slot := band.slotIndex(g)
	if band.loadedGroup[slot] != g {
		slotMinY, slotMaxY := band.groupExtent(g)
		slotH := slotMaxY - slotMinY
		clear(band.slotBuf(slot)[:slotH*band.bandW])
		band.loadedGroup[slot] = g
		band.slotMinY[slot] = slotMinY
		blks := band.blocks[band.groupOff[g]:band.groupOff[g+1]]
		if len(blks) > 0 {
			var work decodeWork
			slotBounds := image.Rect(band.bounds.Min.X, slotMinY, band.bounds.Max.X, slotMaxY)
			for _, blk := range blks {
				if err := work.add(source, blk); err != nil {
					return nil, err
				}
			}
			if err := work.runTasksWithPool(ctx, pool, workers, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
				decoded, err := decodePacketBlockWithScratch(wctx, source, blks[idx], band.orientation, rc.style, rc.roi, band.precision, scratch, reuseBlock)
				if err != nil {
					return err
				}
				storeRollingBandBlock(decoded, blks[idx], band, uint8(slot), slotBounds, rc.reversible)
				return nil
			}); err != nil {
				return nil, err
			}
		}
	}
	return band.row(y), nil
}

// getChildRow 按需递归推进低级滚动窗并产出指定逻辑行（跨组时自动安全调度多核解码）
// 入参: ctx Context, source 输入源, s 分解级索引, y 目标行号, workers 并发上限, pool 持久化工作池
// 返回: []T 行样本切片, error 错误信息
func (rc *rollingComp[T]) getChildRow(ctx context.Context, source *inputSource, s, y int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	if st.h <= 1 {
		if st.evenY == 0 {
			dst := st.eBuf[0]
			if !st.reversible {
				dst = st.e1Buf[0]
			}
			return rc.buildChildLowRow(ctx, source, s, 0, dst, workers, pool)
		}
		dst := st.hBuf[0]
		if !st.reversible {
			dst = st.o0Buf[0]
		}
		row, err := rc.buildChildHighRow(ctx, source, s, 0, dst, workers, pool)
		if err != nil {
			return nil, err
		}
		rollingHalfRow(row, st.reversible)
		return row, nil
	}
	if st.reversible {
		if (y & 1) == st.evenY {
			return rc.ensureChildE53(ctx, source, s, y>>1, workers, pool)
		}
		return rc.ensureChildO53(ctx, source, s, y>>1, workers, pool)
	}
	if (y & 1) == st.evenY {
		return rc.ensureChildE2_97(ctx, source, s, y>>1, workers, pool)
	}
	return rc.ensureChildO2_97(ctx, source, s, y>>1, workers, pool)
}

// buildChildLowRow 组装低级分解级的LL+HL单行并执行水平逆小波变换
// 入参: ctx Context, source 输入源, s 分解级索引, i 低频行号, dst 目标行缓冲, workers 并发上限, pool 持久化工作池
// 返回: []T 水平逆变换后行切片, error 错误信息
func (rc *rollingComp[T]) buildChildLowRow(ctx context.Context, source *inputSource, s, i int, dst []T, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	if st.lowW > 0 {
		var llRow []T
		var err error
		if st.child == nil {
			llRow, err = rc.ensureBandRow(ctx, source, &st.llBand, i, workers, pool)
		} else {
			llRow, err = rc.getChildRow(ctx, source, s+1, i, workers, pool)
		}
		if err != nil {
			return nil, err
		}
		copy(dst[:st.lowW], llRow)
	}
	if st.highW > 0 {
		hlRow, err := rc.ensureBandRow(ctx, source, &st.hlBand, i, workers, pool)
		if err != nil {
			return nil, err
		}
		copy(dst[st.lowW:st.w], hlRow)
	}
	rollingHorizInverse(dst[:st.w], rc.lowScratch[:st.w], st.originX, st.reversible)
	return dst[:st.w], nil
}

// buildChildHighRow 组装低级分解级的LH+HH单行并执行水平逆小波变换
// 入参: ctx Context, source 输入源, s 分解级索引, j 高频行号, dst 目标行缓冲, workers 并发上限, pool 持久化工作池
// 返回: []T 水平逆变换后行切片, error 错误信息
func (rc *rollingComp[T]) buildChildHighRow(ctx context.Context, source *inputSource, s, j int, dst []T, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	if st.lowW > 0 {
		lhRow, err := rc.ensureBandRow(ctx, source, &st.lhBand, j, workers, pool)
		if err != nil {
			return nil, err
		}
		copy(dst[:st.lowW], lhRow)
	}
	if st.highW > 0 {
		hhRow, err := rc.ensureBandRow(ctx, source, &st.hhBand, j, workers, pool)
		if err != nil {
			return nil, err
		}
		copy(dst[st.lowW:st.w], hhRow)
	}
	rollingHorizInverse(dst[:st.w], rc.lowScratch[:st.w], st.originX, st.reversible)
	return dst[:st.w], nil
}

// ensureChildH53 推进低级5/3滚动窗高频行H(j)
// 入参: ctx Context, source 输入源, s 分解级索引, j 高频行号, workers 并发上限, pool 持久化工作池
// 返回: []T 高频行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildH53(ctx context.Context, source *inputSource, s, j int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	slot := j & 1
	if st.hIdx[slot] == j {
		return st.hBuf[slot], nil
	}
	row, err := rc.buildChildHighRow(ctx, source, s, j, st.hBuf[slot], workers, pool)
	if err != nil {
		return nil, err
	}
	st.hIdx[slot] = j
	return row, nil
}

// ensureChildE53 推进低级5/3滚动窗偶输出行E(i)
// 入参: ctx Context, source 输入源, s 分解级索引, i 偶行索引, workers 并发上限, pool 持久化工作池
// 返回: []T 偶行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildE53(ctx context.Context, source *inputSource, s, i int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	slot := i & 1
	if st.eIdx[slot] == i {
		return st.eBuf[slot], nil
	}
	hA := max(0, min(st.highCount-1, i-1+st.evenY))
	hB := max(0, min(st.highCount-1, i+st.evenY))
	rHA, err := rc.ensureChildH53(ctx, source, s, hA, workers, pool)
	if err != nil {
		return nil, err
	}
	rHB, err := rc.ensureChildH53(ctx, source, s, hB, workers, pool)
	if err != nil {
		return nil, err
	}
	dst, err := rc.buildChildLowRow(ctx, source, s, i, st.eBuf[slot], workers, pool)
	if err != nil {
		return nil, err
	}
	rollingLift53PredictRow(dst, rHA, rHB)
	st.eIdx[slot] = i
	return dst, nil
}

// ensureChildO53 推进低级5/3滚动窗奇输出行O(j)
// 入参: ctx Context, source 输入源, s 分解级索引, j 奇行索引, workers 并发上限, pool 持久化工作池
// 返回: []T 奇行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildO53(ctx context.Context, source *inputSource, s, j int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	if st.oIdx == j {
		return st.oBuf, nil
	}
	eA := max(0, min(st.lowCount-1, j-st.evenY))
	eB := max(0, min(st.lowCount-1, j+1-st.evenY))
	rEA, err := rc.ensureChildE53(ctx, source, s, eA, workers, pool)
	if err != nil {
		return nil, err
	}
	rEB, err := rc.ensureChildE53(ctx, source, s, eB, workers, pool)
	if err != nil {
		return nil, err
	}
	rH, err := rc.ensureChildH53(ctx, source, s, j, workers, pool)
	if err != nil {
		return nil, err
	}
	rollingLift53UpdateOutRow(st.oBuf, rH, rEA, rEB)
	st.oIdx = j
	return st.oBuf, nil
}

// ensureChildO0_97 推进低级9/7滚动窗缩放高频行O0(j)
// 入参: ctx Context, source 输入源, s 分解级索引, j 高频行号, workers 并发上限, pool 持久化工作池
// 返回: []T 行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildO0_97(ctx context.Context, source *inputSource, s, j int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	slot := j & 1
	if st.o0Idx[slot] == j {
		return st.o0Buf[slot], nil
	}
	row, err := rc.buildChildHighRow(ctx, source, s, j, st.o0Buf[slot], workers, pool)
	if err != nil {
		return nil, err
	}
	rollingScaleCopy97Row(row, row, false)
	st.o0Idx[slot] = j
	return row, nil
}

// ensureChildE1_97 推进低级9/7滚动窗第一阶段偶行E1(i)
// 入参: ctx Context, source 输入源, s 分解级索引, i 偶行索引, workers 并发上限, pool 持久化工作池
// 返回: []T 行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildE1_97(ctx context.Context, source *inputSource, s, i int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	slot := i & 1
	if st.e1Idx[slot] == i {
		return st.e1Buf[slot], nil
	}
	hA := max(0, min(st.highCount-1, i-1+st.evenY))
	hB := max(0, min(st.highCount-1, i+st.evenY))
	rHA, err := rc.ensureChildO0_97(ctx, source, s, hA, workers, pool)
	if err != nil {
		return nil, err
	}
	rHB, err := rc.ensureChildO0_97(ctx, source, s, hB, workers, pool)
	if err != nil {
		return nil, err
	}
	dst, err := rc.buildChildLowRow(ctx, source, s, i, st.e1Buf[slot], workers, pool)
	if err != nil {
		return nil, err
	}
	rollingScaleCopy97Row(dst, dst, true)
	rollingLift97Row(dst, rHA, rHB, -liftDelta32, -liftDelta)
	st.e1Idx[slot] = i
	return dst, nil
}

// ensureChildO1_97 推进低级9/7滚动窗第二阶段奇行O1(j)
// 入参: ctx Context, source 输入源, s 分解级索引, j 奇行索引, workers 并发上限, pool 持久化工作池
// 返回: []T 行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildO1_97(ctx context.Context, source *inputSource, s, j int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	slot := j & 1
	if st.o1Idx[slot] == j {
		return st.o1Buf[slot], nil
	}
	eA := max(0, min(st.lowCount-1, j-st.evenY))
	eB := max(0, min(st.lowCount-1, j+1-st.evenY))
	rEA, err := rc.ensureChildE1_97(ctx, source, s, eA, workers, pool)
	if err != nil {
		return nil, err
	}
	rEB, err := rc.ensureChildE1_97(ctx, source, s, eB, workers, pool)
	if err != nil {
		return nil, err
	}
	rO0, err := rc.ensureChildO0_97(ctx, source, s, j, workers, pool)
	if err != nil {
		return nil, err
	}
	rollingLift97OutRow(st.o1Buf[slot], rO0, rEA, rEB, -liftGamma32, -liftGamma)
	st.o1Idx[slot] = j
	return st.o1Buf[slot], nil
}

// ensureChildE2_97 推进低级9/7滚动窗最终偶输出行E2(i)
// 入参: ctx Context, source 输入源, s 分解级索引, i 偶行索引, workers 并发上限, pool 持久化工作池
// 返回: []T 行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildE2_97(ctx context.Context, source *inputSource, s, i int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	slot := i & 1
	if st.e2Idx[slot] == i {
		return st.e2Buf[slot], nil
	}
	hA := max(0, min(st.highCount-1, i-1+st.evenY))
	hB := max(0, min(st.highCount-1, i+st.evenY))
	rHA, err := rc.ensureChildO1_97(ctx, source, s, hA, workers, pool)
	if err != nil {
		return nil, err
	}
	rHB, err := rc.ensureChildO1_97(ctx, source, s, hB, workers, pool)
	if err != nil {
		return nil, err
	}
	rE1, err := rc.ensureChildE1_97(ctx, source, s, i, workers, pool)
	if err != nil {
		return nil, err
	}
	rollingLift97OutRow(st.e2Buf[slot], rE1, rHA, rHB, -liftBeta32, -liftBeta)
	st.e2Idx[slot] = i
	return st.e2Buf[slot], nil
}

// ensureChildO2_97 推进低级9/7滚动窗最终奇输出行O2(j)
// 入参: ctx Context, source 输入源, s 分解级索引, j 奇行索引, workers 并发上限, pool 持久化工作池
// 返回: []T 行切片, error 错误信息
func (rc *rollingComp[T]) ensureChildO2_97(ctx context.Context, source *inputSource, s, j int, workers int, pool *waveletPool) ([]T, error) {
	st := &rc.stages[s]
	if st.o2Idx == j {
		return st.o2Buf, nil
	}
	eA := max(0, min(st.lowCount-1, j-st.evenY))
	eB := max(0, min(st.lowCount-1, j+1-st.evenY))
	rEA, err := rc.ensureChildE2_97(ctx, source, s, eA, workers, pool)
	if err != nil {
		return nil, err
	}
	rEB, err := rc.ensureChildE2_97(ctx, source, s, eB, workers, pool)
	if err != nil {
		return nil, err
	}
	rO1, err := rc.ensureChildO1_97(ctx, source, s, j, workers, pool)
	if err != nil {
		return nil, err
	}
	rollingLift97OutRow(st.o2Buf, rO1, rEA, rEB, -liftAlpha32, -liftAlpha)
	st.o2Idx = j
	return st.o2Buf, nil
}

// getChildRowPreloaded 在所有低级子带均已预解码完毕时纯计算推进低级滚动窗（可安全跨分量并发）
// 入参: s 分解级索引, y 目标行号
// 返回: []T 行样本切片
func (rc *rollingComp[T]) getChildRowPreloaded(s, y int) []T {
	st := &rc.stages[s]
	if st.h <= 1 {
		if st.evenY == 0 {
			dst := st.eBuf[0]
			if !st.reversible {
				dst = st.e1Buf[0]
			}
			return rc.buildChildLowRowPreloaded(s, 0, dst)
		}
		dst := st.hBuf[0]
		if !st.reversible {
			dst = st.o0Buf[0]
		}
		row := rc.buildChildHighRowPreloaded(s, 0, dst)
		rollingHalfRow(row, st.reversible)
		return row
	}
	if st.reversible {
		if (y & 1) == st.evenY {
			return rc.ensureChildE53Preloaded(s, y>>1)
		}
		return rc.ensureChildO53Preloaded(s, y>>1)
	}
	if (y & 1) == st.evenY {
		return rc.ensureChildE2_97Preloaded(s, y>>1)
	}
	return rc.ensureChildO2_97Preloaded(s, y>>1)
}

// buildChildLowRowPreloaded 在子带已预解码前提下组装LL+HL单行并执行水平逆变换
// 入参: s 分解级索引, i 低频行号, dst 目标行缓冲
// 返回: []T 水平逆变换后行切片
func (rc *rollingComp[T]) buildChildLowRowPreloaded(s, i int, dst []T) []T {
	st := &rc.stages[s]
	if st.lowW > 0 {
		if st.child == nil {
			copy(dst[:st.lowW], st.llBand.row(i))
		} else {
			copy(dst[:st.lowW], rc.getChildRowPreloaded(s+1, i))
		}
	}
	if st.highW > 0 {
		copy(dst[st.lowW:st.w], st.hlBand.row(i))
	}
	rollingHorizInverse(dst[:st.w], rc.lowScratch[:st.w], st.originX, st.reversible)
	return dst[:st.w]
}

// buildChildHighRowPreloaded 在子带已预解码前提下组装LH+HH单行并执行水平逆变换
// 入参: s 分解级索引, j 高频行号, dst 目标行缓冲
// 返回: []T 水平逆变换后行切片
func (rc *rollingComp[T]) buildChildHighRowPreloaded(s, j int, dst []T) []T {
	st := &rc.stages[s]
	if st.lowW > 0 {
		copy(dst[:st.lowW], st.lhBand.row(j))
	}
	if st.highW > 0 {
		copy(dst[st.lowW:st.w], st.hhBand.row(j))
	}
	rollingHorizInverse(dst[:st.w], rc.lowScratch[:st.w], st.originX, st.reversible)
	return dst[:st.w]
}

// ensureChildH53Preloaded 纯计算推进已预解码低级5/3高频行H(j)
// 入参: s 分解级索引, j 高频行号
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildH53Preloaded(s, j int) []T {
	st := &rc.stages[s]
	slot := j & 1
	if st.hIdx[slot] == j {
		return st.hBuf[slot]
	}
	row := rc.buildChildHighRowPreloaded(s, j, st.hBuf[slot])
	st.hIdx[slot] = j
	return row
}

// ensureChildE53Preloaded 纯计算推进已预解码低级5/3偶输出行E(i)
// 入参: s 分解级索引, i 偶行索引
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildE53Preloaded(s, i int) []T {
	st := &rc.stages[s]
	slot := i & 1
	if st.eIdx[slot] == i {
		return st.eBuf[slot]
	}
	hA := max(0, min(st.highCount-1, i-1+st.evenY))
	hB := max(0, min(st.highCount-1, i+st.evenY))
	rHA := rc.ensureChildH53Preloaded(s, hA)
	rHB := rc.ensureChildH53Preloaded(s, hB)
	dst := rc.buildChildLowRowPreloaded(s, i, st.eBuf[slot])
	rollingLift53PredictRow(dst, rHA, rHB)
	st.eIdx[slot] = i
	return dst
}

// ensureChildO53Preloaded 纯计算推进已预解码低级5/3奇输出行O(j)
// 入参: s 分解级索引, j 奇行索引
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildO53Preloaded(s, j int) []T {
	st := &rc.stages[s]
	if st.oIdx == j {
		return st.oBuf
	}
	eA := max(0, min(st.lowCount-1, j-st.evenY))
	eB := max(0, min(st.lowCount-1, j+1-st.evenY))
	rEA := rc.ensureChildE53Preloaded(s, eA)
	rEB := rc.ensureChildE53Preloaded(s, eB)
	rH := rc.ensureChildH53Preloaded(s, j)
	rollingLift53UpdateOutRow(st.oBuf, rH, rEA, rEB)
	st.oIdx = j
	return st.oBuf
}

// ensureChildO0_97Preloaded 纯计算推进已预解码低级9/7缩放高频行O0(j)
// 入参: s 分解级索引, j 高频行号
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildO0_97Preloaded(s, j int) []T {
	st := &rc.stages[s]
	slot := j & 1
	if st.o0Idx[slot] == j {
		return st.o0Buf[slot]
	}
	row := rc.buildChildHighRowPreloaded(s, j, st.o0Buf[slot])
	rollingScaleCopy97Row(row, row, false)
	st.o0Idx[slot] = j
	return row
}

// ensureChildE1_97Preloaded 纯计算推进已预解码低级9/7第一阶段偶行E1(i)
// 入参: s 分解级索引, i 偶行索引
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildE1_97Preloaded(s, i int) []T {
	st := &rc.stages[s]
	slot := i & 1
	if st.e1Idx[slot] == i {
		return st.e1Buf[slot]
	}
	hA := max(0, min(st.highCount-1, i-1+st.evenY))
	hB := max(0, min(st.highCount-1, i+st.evenY))
	rHA := rc.ensureChildO0_97Preloaded(s, hA)
	rHB := rc.ensureChildO0_97Preloaded(s, hB)
	dst := rc.buildChildLowRowPreloaded(s, i, st.e1Buf[slot])
	rollingScaleCopy97Row(dst, dst, true)
	rollingLift97Row(dst, rHA, rHB, -liftDelta32, -liftDelta)
	st.e1Idx[slot] = i
	return dst
}

// ensureChildO1_97Preloaded 纯计算推进已预解码低级9/7第二阶段奇行O1(j)
// 入参: s 分解级索引, j 奇行索引
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildO1_97Preloaded(s, j int) []T {
	st := &rc.stages[s]
	slot := j & 1
	if st.o1Idx[slot] == j {
		return st.o1Buf[slot]
	}
	eA := max(0, min(st.lowCount-1, j-st.evenY))
	eB := max(0, min(st.lowCount-1, j+1-st.evenY))
	rEA := rc.ensureChildE1_97Preloaded(s, eA)
	rEB := rc.ensureChildE1_97Preloaded(s, eB)
	rO0 := rc.ensureChildO0_97Preloaded(s, j)
	rollingLift97OutRow(st.o1Buf[slot], rO0, rEA, rEB, -liftGamma32, -liftGamma)
	st.o1Idx[slot] = j
	return st.o1Buf[slot]
}

// ensureChildE2_97Preloaded 纯计算推进已预解码低级9/7最终偶输出行E2(i)
// 入参: s 分解级索引, i 偶行索引
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildE2_97Preloaded(s, i int) []T {
	st := &rc.stages[s]
	slot := i & 1
	if st.e2Idx[slot] == i {
		return st.e2Buf[slot]
	}
	hA := max(0, min(st.highCount-1, i-1+st.evenY))
	hB := max(0, min(st.highCount-1, i+st.evenY))
	rHA := rc.ensureChildO1_97Preloaded(s, hA)
	rHB := rc.ensureChildO1_97Preloaded(s, hB)
	rE1 := rc.ensureChildE1_97Preloaded(s, i)
	rollingLift97OutRow(st.e2Buf[slot], rE1, rHA, rHB, -liftBeta32, -liftBeta)
	st.e2Idx[slot] = i
	return st.e2Buf[slot]
}

// ensureChildO2_97Preloaded 纯计算推进已预解码低级9/7最终奇输出行O2(j)
// 入参: s 分解级索引, j 奇行索引
// 返回: []T 行切片
func (rc *rollingComp[T]) ensureChildO2_97Preloaded(s, j int) []T {
	st := &rc.stages[s]
	if st.o2Idx == j {
		return st.o2Buf
	}
	eA := max(0, min(st.lowCount-1, j-st.evenY))
	eB := max(0, min(st.lowCount-1, j+1-st.evenY))
	rEA := rc.ensureChildE2_97Preloaded(s, eA)
	rEB := rc.ensureChildE2_97Preloaded(s, eB)
	rO1 := rc.ensureChildO1_97Preloaded(s, j)
	rollingLift97OutRow(st.o2Buf, rO1, rEA, rEB, -liftAlpha32, -liftAlpha)
	st.o2Idx = j
	return st.o2Buf
}
