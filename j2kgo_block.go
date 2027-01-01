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
	"math"
	"math/bits"
)

// 子带方向，低频在前，其余按水平高频、垂直高频和双向高频排列
const (
	bandLL bandOrientation = iota
	bandHL
	bandLH
	bandHH
)

// t1MaxColElems 含左右1列哨兵的最大合法码块条带列打包状态数量，覆盖819×5宽扁码块上界1642并取2048
const t1MaxColElems = 2048

// t1MaxMagElems 4行条带列优先幅度与最低位平面缓冲上界，覆盖819×5宽扁码块6552并取8192
const t1MaxMagElems = 8192

// 单uint32列打包状态字位布局，覆盖本列4行及上下相邻条带各1行边界
const (
	colSigMask    uint32 = 0x0000003f
	colVisMask    uint32 = 0x000f0000
	colSigVisMask uint32 = colSigMask | colVisMask
	colUpSigBit   uint32 = 1 << 0
	colDnSigBit   uint32 = 1 << 5
)

// 8邻域显著位掩码，用于列查找表到显著性上下文表的映射
const (
	t1NbrW  uint16 = 1 << 0
	t1NbrE  uint16 = 1 << 1
	t1NbrN  uint16 = 1 << 2
	t1NbrS  uint16 = 1 << 3
	t1NbrNW uint16 = 1 << 4
	t1NbrNE uint16 = 1 << 5
	t1NbrSW uint16 = 1 << 6
	t1NbrSE uint16 = 1 << 7
)

// 4行条带级聚合标志，用于整条全零与全显著快跳
const (
	stripeHasNbr uint8 = 1 << iota
	stripeHasSig
	stripeHasVisited
)

// blockContexts 保存各子带方向和邻接显著状态对应的上下文索引
var blockContexts = makeBlockContexts()

// t1NbrLeftLUT、t1NbrMidLUT与t1NbrRightLUT将左中右三列6位显著掩码映射为整列4行的8邻域掩码
var (
	t1NbrLeftLUT, t1NbrMidLUT, t1NbrRightLUT = makeColNbrLUTs()
	t1VertSigCtx                             = [4][2]uint8{{0, 3}, {0, 5}, {0, 3}, {0, 1}}
	colSignLUT                               = makeColSignLUT()
)

// bandOrientation 小波子带方向
type bandOrientation uint8

// blockSegment 保存一个编码段的编码遍数和数据
type blockSegment struct {
	data   []byte
	passes int
}

// encodedBlock 保存码块有效位平面及编码段
type encodedBlock struct {
	bitPlanes int
	segments  []blockSegment
}

// codeBlock 保存条带列优先系数幅度、32位列打包状态表及逐遍编解码状态
type codeBlock struct {
	width, height   int
	colStride       int
	colDirtyStripes int
	orientation     bandOrientation
	style           CodeBlockStyle
	roi             uint8
	precision       uint8
	use32           bool
	hasSig          bool
	colAllDirty     bool
	uniformLow      bool
	commonLow       uint8
	roiDirty        bool
	mag32           []uint32
	magnitude       []uint64
	colStates       []uint32
	lowest          []uint8
	rowSig          [16]uint64
	stripeState     [256]uint8
	stripeUnsig     [256]uint16
	stripeOr32      [256]uint32
	stripeOr32Valid bool
	roiBits         [128]uint64
}

// reuseCodeBlock 校验码块参数并初始化32位列打包状态与条带列优先幅度缓冲，复用时仅清脏条带或预写符号位
// 入参: buffer 已单独计入预算的复用缓冲，可为nil, width 宽度, height 高度, orientation 子带方向, style 编码方式, use32 是否使用32位幅度缓冲, limits 当前码块资源限制
// 返回: *codeBlock 码块, error 错误信息
func reuseCodeBlock(buffer *codeBlock, width, height int, orientation bandOrientation, style CodeBlockStyle, use32 bool, limits Limits) (*codeBlock, error) {
	if width < 1 || height < 1 || width > 1024 || height > 1024 || width*height > 4096 || orientation > bandHH || style&^63 != 0 {
		return nil, FormatError("code-block dimensions or coding style")
	}
	limits = limits.normalized()
	n := width * height
	if _, err := checkedProduct("code-block memory", uint64(n), 11, limits.MaxMemoryBytes); err != nil {
		return nil, err
	}
	colStride := width + 2
	stripes := (height + 3) >> 2
	colN := stripes * colStride
	magN := stripes * (width << 2)
	reallocatedCol := false
	if buffer == nil {
		buffer = &codeBlock{
			mag32:     make([]uint32, magN),
			colStates: make([]uint32, max(colN, t1MaxColElems)),
			lowest:    make([]uint8, magN),
		}
		reallocatedCol = true
	} else {
		if cap(buffer.mag32) < magN {
			buffer.mag32 = make([]uint32, max(magN, t1MaxMagElems))
		}
		if cap(buffer.lowest) < magN {
			buffer.lowest = make([]uint8, max(magN, t1MaxMagElems))
		}
		if cap(buffer.colStates) < colN {
			buffer.colStates = make([]uint32, max(colN, t1MaxColElems))
			reallocatedCol = true
		}
	}
	sameShape := buffer.width == width && buffer.height == height && buffer.colStride == colStride
	needUnsig := !sameShape
	if buffer.colAllDirty {
		oldStripes := max(buffer.colDirtyStripes, (buffer.height+3)>>2)
		if !reallocatedCol && oldStripes > 0 && buffer.colStride > 0 {
			dirtyLen := min(oldStripes*buffer.colStride, cap(buffer.colStates))
			clear(buffer.colStates[:dirtyLen])
		}
		clear(buffer.stripeState[:oldStripes])
		clear(buffer.rowSig[:(oldStripes+15)>>4])
		buffer.colAllDirty = false
		buffer.colDirtyStripes = 0
		needUnsig = true
	} else if buffer.colDirtyStripes > 0 {
		oldStripes := buffer.colDirtyStripes
		oldStride := buffer.colStride
		if reallocatedCol {
			clear(buffer.stripeState[:oldStripes])
			needUnsig = true
		} else {
			fullCols := buffer.colStates[:cap(buffer.colStates)]
			for sIdx := range oldStripes {
				if buffer.stripeState[sIdx] == 0 {
					continue
				}
				base := sIdx * oldStride
				clear(fullCols[base : base+oldStride])
				buffer.stripeState[sIdx] = 0
				if sameShape {
					rows := min(4, height-sIdx*4)
					buffer.stripeUnsig[sIdx] = uint16(rows * width)
				}
			}
		}
		clear(buffer.rowSig[:(oldStripes+15)>>4])
		buffer.colDirtyStripes = 0
	}
	buffer.stripeOr32Valid = false
	if needUnsig {
		for sIdx := range stripes {
			rows := min(4, height-sIdx*4)
			buffer.stripeUnsig[sIdx] = uint16(rows * width)
		}
	}
	if buffer.roiDirty {
		clear(buffer.roiBits[:])
		buffer.roiDirty = false
	}
	lowest := buffer.lowest[:magN]
	mag32 := buffer.mag32[:magN]
	mag64 := buffer.magnitude
	if !use32 {
		if cap(mag64) < magN {
			mag64 = make([]uint64, magN)
		} else {
			mag64 = mag64[:magN]
		}
	}
	buffer.width = width
	buffer.height = height
	buffer.colStride = colStride
	buffer.orientation = orientation
	buffer.style = style
	buffer.roi = 0
	buffer.precision = 62
	buffer.use32 = use32
	buffer.hasSig = false
	buffer.uniformLow = false
	buffer.commonLow = 0
	buffer.mag32 = mag32
	buffer.magnitude = mag64
	buffer.colStates = buffer.colStates[:colN]
	buffer.lowest = lowest
	return buffer, nil
}

// newScratchBlockBuffer 分配工作池复用的轻量化码块缓冲，按需延迟分配列打包状态表
// 入参: samples 最大码块样本数
// 返回: *codeBlock 空白工作缓冲
func newScratchBlockBuffer(samples int) *codeBlock {
	return &codeBlock{
		mag32:  make([]uint32, samples),
		lowest: make([]uint8, samples),
	}
}

// encodePreparedBlock 在已填充样本的复用码块上执行T1编码并按需增量计算率失真点
// 入参: ctx Context, b 已加载幅度与标志的码块, planes 有效位平面数, initBase 背景初始失真, initROI ROI未缩放初始失真, needRates 是否计算逐遍截断点
// 返回: encodedBlock 已编码码块, []ratePoint 逐遍截断点, error 错误信息
func encodePreparedBlock(ctx context.Context, b *codeBlock, planes int, initBase, initROI float64, needRates bool) (encodedBlock, []ratePoint, error) {
	return encodePreparedBlockWithScratch(ctx, b, planes, initBase, initROI, needRates, nil)
}

// encodePreparedBlockWithScratch 复用工作缓冲执行T1编码并紧凑输出码段字节，消除MQ编码缓冲反复倍增扩容
// 入参: ctx Context, b 已加载幅度与标志的码块, planes 有效位平面数, initBase 背景初始失真, initROI ROI未缩放初始失真, needRates 是否计算逐遍截断点, scratch 可选工作复用缓冲
// 返回: encodedBlock 已编码码块, []ratePoint 逐遍截断点, error 错误信息
func encodePreparedBlockWithScratch(ctx context.Context, b *codeBlock, planes int, initBase, initROI float64, needRates bool, scratch *blockScratch) (encodedBlock, []ratePoint, error) {
	enc, pts, _, err := encodePreparedBlockWithArena(ctx, b, planes, initBase, initROI, needRates, 1, scratch, nil)
	return enc, pts, err
}

// encodePreparedBlockWithArena 复用工作缓冲执行T1编码，并在提供瓦片级Arena时单次切分码字、码段与压缩后的率失真点
// 入参: ctx Context, b 已加载幅度与标志的码块, planes 有效位平面数, initBase 背景初始失真, initROI ROI未缩放初始失真, needRates 是否计算逐遍截断点, distWeight 失真加权系数, scratch 可选工作复用缓冲, arena 可选瓦片级输出Arena
// 返回: encodedBlock 已编码码块, []ratePoint 截断点切片, []ratePoint 全量前缀切片, error 错误信息
func encodePreparedBlockWithArena(ctx context.Context, b *codeBlock, planes int, initBase, initROI float64, needRates bool, distWeight float64, scratch *blockScratch, arena *encodeBlockArena) (encodedBlock, []ratePoint, []ratePoint, error) {
	if err := ctx.Err(); err != nil {
		return encodedBlock{}, nil, nil, err
	}
	result := encodedBlock{bitPlanes: planes}
	if planes == 0 {
		if needRates {
			if arena != nil {
				var zeroPt [1]ratePoint
				_, pts, _, err := arena.commit(nil, nil, nil, zeroPt[:], nil)
				return result, pts, nil, err
			}
			return result, []ratePoint{{}}, nil, nil
		}
		return result, nil, nil, nil
	}
	total := 3*planes - 2
	var points []ratePoint
	var shiftBuf [876]int
	distBase, distROI := initBase, initROI
	roiShift2 := 2 * int(b.roi)
	if needRates {
		if arena != nil && scratch != nil {
			if cap(scratch.ptsBuf) < total+1 {
				scratch.ptsBuf = make([]ratePoint, total+1)
			} else {
				scratch.ptsBuf = scratch.ptsBuf[:total+1]
				scratch.ptsBuf[0] = ratePoint{}
			}
			points = scratch.ptsBuf
		} else {
			points = make([]ratePoint, total+1)
		}
		initDist := max(0.0, distBase)
		if distROI > 0 {
			initDist += math.Ldexp(distROI, roiShift2)
		}
		points[0].distortion = initDist
	}
	style := b.style
	if style&(CodeBlockTerminate|CodeBlockBypass) == 0 {
		var mqBuf []byte
		if scratch != nil {
			mqBuf = scratch.mqBuf
		}
		mq := newMQEncoderWithBuf(mqBuf)
		for pass := range total {
			plane := planes - 1 - (pass+2)/3
			kind := (pass + 2) % 3
			var dBase, dROI float64
			switch kind {
			case 0:
				dBase, dROI = b.encodeSPPMQ(plane, &mq, needRates)
			case 1:
				dBase, dROI = b.encodeMRPMQ(plane, &mq, needRates)
			case 2:
				dBase, dROI = b.encodeCUPMQ(plane, &mq, needRates)
			}
			if needRates {
				distBase += dBase
				distROI += dROI
				if plane < int(b.roi) || (plane == int(b.roi) && kind == 2) {
					distROI = 0
				}
				if pass == total-1 {
					distBase, distROI = 0, 0
				}
				distortion := max(0.0, distBase)
				if distROI > 0 {
					distortion += math.Ldexp(distROI, roiShift2)
				}
				points[pass+1] = ratePoint{passes: pass + 1, distortion: distortion}
				shiftBuf[pass] = mq.shifts()
			}
			if style&CodeBlockReset != 0 {
				mq.states = mqInitEncStates
			}
		}
		var data []byte
		if style&CodeBlockPredictable != 0 {
			data = mq.finishPredictable()
		} else {
			data = mq.finish()
		}
		if len(data) > 0 && data[len(data)-1] == 255 {
			data = data[:len(data)-1]
		}
		if needRates {
			fillMQPassRates(points[1:total+1], shiftBuf[:total], data, 0)
		}
		if arena != nil {
			var hullPts, rawPref []ratePoint
			if needRates {
				for n := range points {
					points[n].distortion *= distWeight
				}
				if len(points) > 165 {
					rawPref = points
					hullBuf := make([]ratePoint, len(points))
					copy(hullBuf, points)
					hullPts = rateHull(hullBuf)
				} else {
					hullPts = rateHull(points)
				}
			}
			segLen := [1]int{len(data)}
			segPass := [1]int{total}
			segs, outPts, outPref, err := arena.commit(data, segLen[:], segPass[:], hullPts, rawPref)
			if scratch != nil {
				scratch.mqBuf = mq.data[:0]
			}
			if err != nil {
				return encodedBlock{}, nil, nil, err
			}
			result.segments = segs
			return result, outPts, outPref, nil
		}
		var out []byte
		if len(data) > 0 {
			out = make([]byte, len(data))
			copy(out, data)
		}
		if scratch != nil {
			scratch.mqBuf = mq.data[:0]
		}
		result.segments = []blockSegment{{data: out, passes: total}}
		return result, points, nil, nil
	}
	var segLens [876]int
	var segPasses [876]int
	segCount := 0
	var staged []byte
	if scratch != nil {
		staged = scratch.codewordBuf[:0]
	}
	byteOffset := 0
	states := mqInitEncStates
	for first := 0; first < total; {
		count := blockSegmentPasses(first, total, style)
		raw := blockRawPass(first, style)
		var data []byte
		if raw {
			var writer packetWriter
			for pass := first; pass < first+count; pass++ {
				plane := planes - 1 - (pass+2)/3
				kind := (pass + 2) % 3
				var dBase, dROI float64
				if kind == 0 {
					dBase, dROI = b.encodeSPPRaw(plane, &writer, needRates)
				} else {
					dBase, dROI = b.encodeMRPRaw(plane, &writer, needRates)
				}
				if needRates {
					distBase += dBase
					distROI += dROI
					if plane < int(b.roi) {
						distROI = 0
					}
					if pass == total-1 {
						distBase, distROI = 0, 0
					}
					distortion := max(0.0, distBase)
					if distROI > 0 {
						distortion += math.Ldexp(distROI, roiShift2)
					}
					points[pass+1] = ratePoint{passes: pass + 1, distortion: distortion}
					pos := writer.length
					if writer.used > 0 {
						pos++
					}
					shiftBuf[pass-first] = pos
				}
				if style&CodeBlockReset != 0 {
					states = mqInitEncStates
				}
			}
			writer.finishRaw(style&CodeBlockPredictable != 0)
			data = writer.data
		} else {
			var mqBuf []byte
			if scratch != nil {
				mqBuf = scratch.mqBuf
			}
			mq := newMQEncoderWithBuf(mqBuf)
			mq.states = states
			for pass := first; pass < first+count; pass++ {
				plane := planes - 1 - (pass+2)/3
				kind := (pass + 2) % 3
				var dBase, dROI float64
				switch kind {
				case 0:
					dBase, dROI = b.encodeSPPMQ(plane, &mq, needRates)
				case 1:
					dBase, dROI = b.encodeMRPMQ(plane, &mq, needRates)
				case 2:
					dBase, dROI = b.encodeCUPMQ(plane, &mq, needRates)
				}
				if needRates {
					distBase += dBase
					distROI += dROI
					if plane < int(b.roi) || (plane == int(b.roi) && kind == 2) {
						distROI = 0
					}
					if pass == total-1 {
						distBase, distROI = 0, 0
					}
					distortion := max(0.0, distBase)
					if distROI > 0 {
						distortion += math.Ldexp(distROI, roiShift2)
					}
					points[pass+1] = ratePoint{passes: pass + 1, distortion: distortion}
					shiftBuf[pass-first] = mq.shifts()
				}
				if style&CodeBlockReset != 0 {
					mq.states = mqInitEncStates
				}
			}
			states = mq.states
			if style&CodeBlockPredictable != 0 {
				data = mq.finishPredictable()
			} else {
				data = mq.finish()
			}
			if scratch != nil {
				scratch.mqBuf = mq.data[:0]
			}
		}
		if len(data) > 0 && data[len(data)-1] == 255 {
			data = data[:len(data)-1]
		}
		if needRates {
			if raw {
				fillRawPassRates(points[first+1:first+count+1], shiftBuf[:count], data, byteOffset)
			} else {
				fillMQPassRates(points[first+1:first+count+1], shiftBuf[:count], data, byteOffset)
			}
			byteOffset += len(data)
		}
		staged = append(staged, data...)
		segLens[segCount] = len(data)
		segPasses[segCount] = count
		segCount++
		first += count
	}
	if arena != nil {
		var hullPts, rawPref []ratePoint
		if needRates {
			for n := range points {
				points[n].distortion *= distWeight
			}
			if len(points) > 165 {
				rawPref = points
				hullBuf := make([]ratePoint, len(points))
				copy(hullBuf, points)
				hullPts = rateHull(hullBuf)
			} else {
				hullPts = rateHull(points)
			}
		}
		segs, outPts, outPref, err := arena.commit(staged, segLens[:segCount], segPasses[:segCount], hullPts, rawPref)
		if scratch != nil {
			scratch.codewordBuf = staged[:0]
		}
		if err != nil {
			return encodedBlock{}, nil, nil, err
		}
		result.segments = segs
		return result, outPts, outPref, nil
	}
	var out []byte
	if len(staged) > 0 {
		out = make([]byte, len(staged))
		copy(out, staged)
	}
	if scratch != nil {
		scratch.codewordBuf = staged[:0]
	}
	segments := make([]blockSegment, segCount)
	pos := 0
	for i := range segCount {
		n := segLens[i]
		var segData []byte
		if n > 0 {
			segData = out[pos : pos+n : pos+n]
			pos += n
		}
		segments[i] = blockSegment{data: segData, passes: segPasses[i]}
	}
	result.segments = segments
	return result, points, nil, nil
}

// decodeCodeBlockBuffer 使用当前工作Goroutine的缓冲解码码块，不保留上一码块状态
// 入参: ctx Context, encoded 码块数据, shift ROI移位量, precision 量化幅度位数, width 宽度, height 高度, orientation 子带方向, style 编码方式, limits 当前码块资源限制, buffer 已单独计入预算的复用缓冲，可为nil
// 返回: *codeBlock 系数与细化状态，下一次复用前有效, error 错误信息
func decodeCodeBlockBuffer(ctx context.Context, encoded encodedBlock, shift uint8, precision int, width, height int, orientation bandOrientation, style CodeBlockStyle, limits Limits, buffer *codeBlock) (*codeBlock, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if precision < 0 || precision > 62 || encoded.bitPlanes < 0 || encoded.bitPlanes > min(292, precision+int(shift)) {
		return nil, UnsupportedError("code-block coefficient precision")
	}
	use32 := min(precision, encoded.bitPlanes) <= 30
	b, err := reuseCodeBlock(buffer, width, height, orientation, style, use32, limits)
	if err != nil {
		return nil, err
	}
	b.roi = shift
	b.precision = uint8(precision)
	if err := b.decode(encoded); err != nil {
		return nil, err
	}
	return b, nil
}

// blockRawPass 判断当前遍是否使用算术编码旁路
// 入参: pass 编码遍索引, style 编码方式
// 返回: bool 是否使用旁路位流
func blockRawPass(pass int, style CodeBlockStyle) bool {
	return style&CodeBlockBypass != 0 && pass >= 10 && (pass+2)%3 != 2
}

// blockSegmentPasses 计算当前编码段可容纳的编码遍数
// 入参: first 当前遍索引, total 总遍数, style 编码方式
// 返回: int 编码遍数
func blockSegmentPasses(first, total int, style CodeBlockStyle) int {
	if first >= total {
		return 0
	}
	if style&CodeBlockTerminate != 0 {
		return 1
	}
	if style&CodeBlockBypass == 0 {
		return total - first
	}
	if first < 10 {
		return min(10-first, total-first)
	}
	if (first+2)%3 == 0 {
		return min(2, total-first)
	}
	return 1
}

// makeBlockContexts 构造各子带的显著性上下文表
// 返回: [4][256]uint8 上下文表
func makeBlockContexts() [4][256]uint8 {
	var table [4][256]uint8
	for orientation := bandLL; orientation <= bandHH; orientation++ {
		for mask := range 256 {
			h := bits.OnesCount8(uint8(mask) & 3)
			v := bits.OnesCount8(uint8(mask) & 12)
			d := bits.OnesCount8(uint8(mask) & 240)
			table[orientation][mask] = uint8(blockSignificanceContext(orientation, h, v, d))
		}
	}
	return table
}

// blockSignificanceContext 根据水平、垂直和对角方向的显著系数数量确定上下文
// 入参: orientation 子带方向, h 水平计数, v 垂直计数, d 对角计数
// 返回: int 上下文索引
func blockSignificanceContext(orientation bandOrientation, h, v, d int) int {
	if orientation == bandHH {
		hv := h + v
		switch d {
		case 0:
			return min(hv, 2)
		case 1:
			return 3 + min(hv, 2)
		case 2:
			if hv == 0 {
				return 6
			}
			return 7
		default:
			return 8
		}
	}
	if orientation == bandHL {
		h, v = v, h
	}
	if h == 2 {
		return 8
	}
	if h == 1 {
		if v != 0 {
			return 7
		}
		if d != 0 {
			return 6
		}
		return 5
	}
	if v == 2 {
		return 4
	}
	if v == 1 {
		return 3
	}
	return min(d, 2)
}

// makeColNbrLUTs 预计算左中右三列6位显著掩码到整列4行8邻域掩码的查找表
// 返回: [64]uint32 左列邻域表, [64]uint32 中列邻域表, [64]uint32 右列邻域表
func makeColNbrLUTs() ([64]uint32, [64]uint32, [64]uint32) {
	var left, mid, right [64]uint32
	for sig6 := range uint32(64) {
		var lv, mv, rv uint32
		for r := range uint(4) {
			var lm, mm, rm uint32
			if sig6&(1<<r) != 0 {
				lm |= uint32(t1NbrNW)
				mm |= uint32(t1NbrN)
				rm |= uint32(t1NbrNE)
			}
			if sig6&(1<<(r+1)) != 0 {
				lm |= uint32(t1NbrW)
				rm |= uint32(t1NbrE)
			}
			if sig6&(1<<(r+2)) != 0 {
				lm |= uint32(t1NbrSW)
				mm |= uint32(t1NbrS)
				rm |= uint32(t1NbrSE)
			}
			shift := r << 3
			lv |= lm << shift
			mv |= mm << shift
			rv |= rm << shift
		}
		left[sig6] = lv
		mid[sig6] = mv
		right[sig6] = rv
	}
	return left, mid, right
}

// makeColSignLUT 针对列打包布局预计算256项4正交邻域符号上下文与预测位表
// 返回: [256]uint8 符号上下文查找表
func makeColSignLUT() [256]uint8 {
	var table [256]uint8
	contrib := func(sig, neg int) int {
		if sig == 0 {
			return 0
		}
		if neg != 0 {
			return -1
		}
		return 1
	}
	for idx := range 256 {
		hc := contrib(idx&1, (idx>>2)&1) + contrib((idx>>1)&1, (idx>>3)&1)
		vc := contrib((idx>>4)&1, (idx>>5)&1) + contrib((idx>>6)&1, (idx>>7)&1)
		hc, vc = max(-1, min(1, hc)), max(-1, min(1, vc))
		xor := uint8(0)
		if hc < 0 || (hc == 0 && vc < 0) {
			hc, vc, xor = -hc, -vc, 1
		}
		cx := 12 + vc
		if hc == 0 {
			if vc == 0 {
				cx = 9
			} else {
				cx = 10
			}
		}
		table[idx] = uint8(cx) | xor<<4
	}
	return table
}

// sampleIndex 返回样本坐标在条带列优先幅度缓冲中的下标
// 入参: x 横坐标, y 纵坐标
// 返回: int 幅度下标
func (b *codeBlock) sampleIndex(x, y int) int {
	return (y>>2)*(b.width<<2) + (x << 2) + (y & 3)
}

// setEncodeSample 写入单个待编码样本的幅度与符号位，自动标记列状态表脏标志
// 入参: x 横坐标, y 纵坐标, mag 幅度, neg 是否为负
func (b *codeBlock) setEncodeSample(x, y int, mag uint64, neg bool) {
	mi := b.sampleIndex(x, y)
	if b.use32 {
		b.mag32[mi] = uint32(mag)
	} else {
		b.magnitude[mi] = mag
	}
	if neg {
		b.colStates[(y>>2)*b.colStride+x+1] |= uint32(1) << (uint(y&3) + 9)
		b.colAllDirty = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
}

// isROI 查询指定样本条带列优先索引是否属于ROI区域
// 入参: index 样本条带列优先索引
// 返回: bool 是否为ROI样本
func (b *codeBlock) isROI(index int) bool {
	return b.roiBits[index>>6]&(uint64(1)<<(uint(index)&63)) != 0
}

// setROI 标记指定样本条带列优先索引属于ROI区域
// 入参: index 样本条带列优先索引
func (b *codeBlock) setROI(index int) {
	b.roiBits[index>>6] |= uint64(1) << (uint(index) & 63)
	b.roiDirty = true
}

// decode 逐遍解码码块，按编码段分离标准MQ路径与旁路路径并判定统一最低有效位平面快路
// 入参: encoded 码块数据
// 返回: error 错误信息
func (b *codeBlock) decode(encoded encodedBlock) error {
	if len(encoded.segments) == 0 {
		return nil
	}
	total, first := max(0, 3*encoded.bitPlanes-2), 0
	if len(encoded.segments) == 1 && !blockRawPass(0, b.style) {
		segment := encoded.segments[0]
		maximum := blockSegmentPasses(0, total, b.style)
		if segment.passes < 1 || segment.passes > maximum {
			return FormatError("code-block segment pass count")
		}
		if b.roi == 0 && encoded.bitPlanes <= int(b.precision) && segment.passes <= total {
			lastPass := segment.passes - 1
			if (lastPass+2)%3 != 0 {
				b.uniformLow = true
				b.commonLow = uint8(encoded.bitPlanes - 1 - (lastPass+2)/3)
			}
		}
		data := segment.data
		if len(data) == 0 {
			data = mqEmptyData[:]
		}
		mq, err := newMQDecoder(data)
		if err != nil {
			return err
		}
		reset := b.style&CodeBlockReset != 0
		for pass := range segment.passes {
			plane := encoded.bitPlanes - 1 - (pass+2)/3
			kind := (pass + 2) % 3
			switch kind {
			case 0:
				b.decodeSPPMQ(plane, &mq)
			case 1:
				b.decodeMRPMQ(plane, &mq)
			case 2:
				if err := b.decodeCUPMQ(plane, &mq); err != nil {
					return err
				}
			}
			if reset {
				mq.states = mqInitDecStates
			}
		}
		return nil
	}
	decodedPasses := 0
	for _, seg := range encoded.segments {
		decodedPasses += seg.passes
	}
	if b.roi == 0 && encoded.bitPlanes <= int(b.precision) && decodedPasses > 0 && decodedPasses <= total {
		lastPass := decodedPasses - 1
		if (lastPass+2)%3 != 0 {
			b.uniformLow = true
			b.commonLow = uint8(encoded.bitPlanes - 1 - (lastPass+2)/3)
		}
	}
	states := mqInitDecStates
	for i, segment := range encoded.segments {
		maximum := blockSegmentPasses(first, total, b.style)
		if segment.passes < 1 || segment.passes > maximum || (segment.passes < maximum && i+1 < len(encoded.segments)) {
			return FormatError("code-block segment pass count")
		}
		if blockRawPass(first, b.style) {
			raw := rawBits{data: segment.data}
			for pass := first; pass < first+segment.passes; pass++ {
				plane := encoded.bitPlanes - 1 - (pass+2)/3
				kind := (pass + 2) % 3
				var err error
				if kind == 0 {
					err = b.decodeSPPRaw(plane, &raw)
				} else {
					err = b.decodeMRPRaw(plane, &raw)
				}
				if err != nil {
					return err
				}
				if b.style&CodeBlockReset != 0 {
					states = mqInitDecStates
				}
			}
			first += segment.passes
			continue
		}
		data := segment.data
		if len(data) == 0 {
			data = mqEmptyData[:]
		}
		mq, err := newMQDecoder(data)
		if err != nil {
			return err
		}
		if i > 0 {
			mq.states = states
		}
		for pass := first; pass < first+segment.passes; pass++ {
			plane := encoded.bitPlanes - 1 - (pass+2)/3
			kind := (pass + 2) % 3
			switch kind {
			case 0:
				b.decodeSPPMQ(plane, &mq)
			case 1:
				b.decodeMRPMQ(plane, &mq)
			case 2:
				if err := b.decodeCUPMQ(plane, &mq); err != nil {
					return err
				}
			}
			if b.style&CodeBlockReset != 0 {
				mq.states = mqInitDecStates
			}
		}
		states = mq.states
		first += segment.passes
	}
	return nil
}

// decodeSPPMQ 执行标准MQ解码端显著性传播遍，按位宽与精度分发至精简专用内核以消除寄存器溢出
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSPPMQ(plane int, mq *mqDecoder) {
	if b.uniformLow && b.use32 {
		b.decodeSPPMQUniform32(plane, mq)
		return
	}
	b.decodeSPPMQSlow(plane, mq)
}

// decodeSPPMQUniform32 在统一最低精度32位模式下采用64位打包MQ状态、条带列优先幅度与8寄存器符号调用执行显著性传播遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSPPMQUniform32(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return
	}
	cols := b.colStates
	ctxTable := &blockContexts[b.orientation&3]
	a, c, ct, cLimit := mq.a, mq.c, mq.ct, mq.cLimit
	planeHi := uint64(plane) << 48
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			l6 := cL & colSigMask
			m6 := cM & colSigMask
			r6 := cR & colSigMask
			lr := l6 | r6
			if lr|m6 == 0 {
				cL, cM = cM, cR
				continue
			}
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			cand := hasNbr4 &^ ((m6 >> 1) & 0xf) & rowMask4
			if cand == 0 {
				cL, cM = cM, cR
				continue
			}
			cM |= cand << 16
			nbr32 := t1NbrLeftLUT[l6] | t1NbrMidLUT[m6] | t1NbrRightLUT[r6]
			mCol := mStripe0 + ((x - 1) << 2)
			for cand != 0 {
				r := bits.TrailingZeros32(cand)
				cand &= cand - 1
				ur := uint(r)
				cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
				st := mq.states[cx]
				qe := uint32(st >> 32)
				a -= qe
				if a > cLimit {
					if st&1 == 0 {
						continue
					}
				} else if cLimit != ^uint32(0) {
					var shift uint32
					var bit uint8
					var nextIdx uint8
					if uint32(c>>32) >= a {
						c -= uint64(a) << 32
						if a < qe {
							bit = uint8(st & 1)
							nextIdx = uint8(st >> 8)
						} else {
							bit = uint8(st&1) ^ 1
							nextIdx = uint8(st >> 16)
						}
						a = qe
						shift = uint32(st>>24) & 15
					} else {
						if a < qe {
							bit = uint8(st&1) ^ 1
							nextIdx = uint8(st >> 16)
						} else {
							bit = uint8(st & 1)
							nextIdx = uint8(st >> 8)
						}
						shift = (2 - (a >> 30)) & 3
					}
					mq.states[cx] = mqPackedStates[nextIdx]
					shift &= 15
					a <<= shift
					if shift <= ct {
						c <<= shift
						ct -= shift
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					} else {
						c, ct = mq.renormBytes(a, c, ct, shift)
						if mq.stdMode {
							cLimit = ^uint32(0)
						} else {
							cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
						}
					}
					if bit == 0 {
						continue
					}
				} else {
					var bit uint8
					var nextSt uint64
					bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
					mq.states[cx] = nextSt
					if bit == 0 {
						continue
					}
				}
				posInfo := uint64(sBase+x) | uint64(stripe+r)<<16 | uint64(mCol+r)<<32 | planeHi
				cM, a, c, ct, cLimit = b.decodeSignColUniform32(mq, cM, posInfo, a, c, ct, cLimit)
				if r+1 < rows {
					nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
					if cM&(uint32(1)<<(ur+2)) == 0 {
						cand |= uint32(1) << (ur + 1)
						cM |= uint32(1) << (17 + ur)
					}
				}
			}
			sCols[x] = cM
			cL, cM = cM, cR
		}
	}
	mq.a, mq.c, mq.ct, mq.cLimit = a, c, ct, cLimit
}

// decodeSPPMQSlow 在通用精度或ROI模式下执行标准MQ解码端显著性传播遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSPPMQSlow(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return
	}
	cols := b.colStates
	ctxTable := &blockContexts[b.orientation&3]
	a, c, ct, cLimit := mq.a, mq.c, mq.ct, mq.cLimit
	planeHi := uint64(plane) << 48
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			l6 := cL & colSigMask
			m6 := cM & colSigMask
			r6 := cR & colSigMask
			lr := l6 | r6
			if lr|m6 == 0 {
				cL, cM = cM, cR
				continue
			}
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			cand := hasNbr4 &^ ((m6 >> 1) & 0xf) & rowMask4
			if cand == 0 {
				cL, cM = cM, cR
				continue
			}
			cM |= cand << 16
			nbr32 := t1NbrLeftLUT[l6] | t1NbrMidLUT[m6] | t1NbrRightLUT[r6]
			for cand != 0 {
				r := bits.TrailingZeros32(cand)
				cand &= cand - 1
				ur := uint(r)
				cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
				st := mq.states[cx]
				qe := uint32(st >> 32)
				a -= qe
				if a > cLimit {
					if st&1 == 0 {
						continue
					}
				} else if cLimit != ^uint32(0) {
					var shift uint32
					var bit uint8
					var nextIdx uint8
					if uint32(c>>32) >= a {
						c -= uint64(a) << 32
						if a < qe {
							bit = uint8(st & 1)
							nextIdx = uint8(st >> 8)
						} else {
							bit = uint8(st&1) ^ 1
							nextIdx = uint8(st >> 16)
						}
						a = qe
						shift = uint32(st>>24) & 15
					} else {
						if a < qe {
							bit = uint8(st&1) ^ 1
							nextIdx = uint8(st >> 16)
						} else {
							bit = uint8(st & 1)
							nextIdx = uint8(st >> 8)
						}
						shift = (2 - (a >> 30)) & 3
					}
					mq.states[cx] = mqPackedStates[nextIdx]
					shift &= 15
					a <<= shift
					if shift <= ct {
						c <<= shift
						ct -= shift
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					} else {
						c, ct = mq.renormBytes(a, c, ct, shift)
						if mq.stdMode {
							cLimit = ^uint32(0)
						} else {
							cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
						}
					}
					if bit == 0 {
						continue
					}
				} else {
					var bit uint8
					var nextSt uint64
					bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
					mq.states[cx] = nextSt
					if bit == 0 {
						continue
					}
				}
				posInfo := uint64(sBase+x) | uint64(stripe+r)<<16 | uint64(mStripe0+((x-1)<<2)+r)<<32 | planeHi
				cM, a, c, ct, cLimit = b.decodeSignCol(mq, cM, posInfo, a, c, ct, cLimit)
				if r+1 < rows {
					nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
					if cM&(uint32(1)<<(ur+2)) == 0 {
						cand |= uint32(1) << (ur + 1)
						cM |= uint32(1) << (17 + ur)
					}
				}
			}
			sCols[x] = cM
			cL, cM = cM, cR
		}
	}
	mq.a, mq.c, mq.ct, mq.cLimit = a, c, ct, cLimit
}

// decodeSPPRaw 执行旁路解码端显著性传播遍
// 入参: plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeSPPRaw(plane int, raw *rawBits) error {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+colStride]
		_ = sCols[w+1]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			l6 := cL & colSigMask
			m6 := cM & colSigMask
			r6 := cR & colSigMask
			lr := l6 | r6
			if lr|m6 == 0 {
				cL, cM = cM, cR
				continue
			}
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			cand := hasNbr4 &^ ((m6 >> 1) & 0xf) & rowMask4
			if cand == 0 {
				cL, cM = cM, cR
				continue
			}
			x0 := x - 1
			for cand != 0 {
				r := bits.TrailingZeros32(cand)
				cand &= cand - 1
				ur := uint(r)
				cM |= uint32(1) << (16 + ur)
				bit, err := raw.bit()
				if err != nil {
					sCols[x] = cM
					return err
				}
				if bit != 0 {
					var err error
					cM, err = b.decodeSignColRaw(cM, sBase, x, stripe+r, r, mStripe0+(x0<<2)+r, plane, raw)
					if err != nil {
						sCols[x] = cM
						return err
					}
					if r+1 < rows && cM&(uint32(1)<<(ur+2)) == 0 {
						cand |= uint32(1) << (ur + 1)
					}
				}
			}
			sCols[x] = cM
			cL, cM = cM, cR
		}
	}
	return nil
}

// decodeMRPMQ 执行标准MQ解码端幅度细化遍，按精度与位宽分发至精简专用内核以消除寄存器溢出
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQ(plane int, mq *mqDecoder) {
	if b.uniformLow && b.use32 {
		b.decodeMRPMQUniform32(plane, mq)
		return
	}
	if b.roi == 0 && b.use32 && plane < int(b.precision) {
		b.decodeMRPMQFast32(plane, mq)
		return
	}
	b.decodeMRPMQSlow(plane, mq)
}

// decodeMRPMQUniform32 在统一最低精度32位模式下通过纯st16热核、满列无乘法快路与独立首细化核执行幅度细化遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQUniform32(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return
	}
	cols := b.colStates
	mag32 := b.mag32
	bitMask := uint32(1) << (uint(plane) & 31)
	a, c, ct, cLimit := mq.a, mq.c, mq.ct, mq.cLimit
	st16 := mq.states[16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		mSlice := mag32[mStripe0 : mStripe0+(w<<2)]
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			firstRef := m &^ (cM >> 24)
			if firstRef != 0 {
				lr := (sCols[x-1] | sCols[x+1]) & colSigMask
				m6 := cM & colSigMask
				hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
				sCols[x] = cM | (firstRef << 24)
				pack := m | (firstRef << 8) | (hasNbr4 << 16)
				if firstRef != m {
					mq.states[16] = st16
					a, c, ct, cLimit = b.decodeMRPFirstCol32(mq, uint32(mStripe0+((x-1)<<2)), pack, bitMask, a, c, ct, cLimit)
					st16 = mq.states[16]
				} else {
					a, c, ct, cLimit = b.decodeMRPFirstCol32(mq, uint32(mStripe0+((x-1)<<2)), pack, bitMask, a, c, ct, cLimit)
				}
				continue
			}
			mCol := (x - 1) << 2
			if m == 0xf {
				colMag := mSlice[mCol : mCol+4]
				for r := range 4 {
					qe := uint32(st16 >> 32)
					a -= qe
					var bit uint8
					if a > cLimit {
						bit = uint8(st16 & 1)
					} else if cLimit != ^uint32(0) {
						var shift uint32
						var nextIdx uint8
						if uint32(c>>32) >= a {
							c -= uint64(a) << 32
							if a < qe {
								bit = uint8(st16 & 1)
								nextIdx = uint8(st16 >> 8)
							} else {
								bit = uint8(st16&1) ^ 1
								nextIdx = uint8(st16 >> 16)
							}
							a = qe
							shift = uint32(st16>>24) & 15
						} else {
							if a < qe {
								bit = uint8(st16&1) ^ 1
								nextIdx = uint8(st16 >> 16)
							} else {
								bit = uint8(st16 & 1)
								nextIdx = uint8(st16 >> 8)
							}
							shift = (2 - (a >> 30)) & 3
						}
						st16 = mqPackedStates[nextIdx]
						shift &= 15
						a <<= shift
						if shift <= ct {
							c <<= shift
							ct -= shift
							cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
						} else {
							c, ct = mq.renormBytes(a, c, ct, shift)
							if mq.stdMode {
								cLimit = ^uint32(0)
							} else {
								cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
							}
						}
					} else {
						bit, st16, a, c, ct, cLimit = mq.decodeSlowStdReg(st16, a, c, ct)
					}
					colMag[r] |= (-uint32(bit)) & bitMask
				}
				continue
			}
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				qe := uint32(st16 >> 32)
				a -= qe
				var bit uint8
				if a > cLimit {
					bit = uint8(st16 & 1)
				} else if cLimit != ^uint32(0) {
					var shift uint32
					var nextIdx uint8
					if uint32(c>>32) >= a {
						c -= uint64(a) << 32
						if a < qe {
							bit = uint8(st16 & 1)
							nextIdx = uint8(st16 >> 8)
						} else {
							bit = uint8(st16&1) ^ 1
							nextIdx = uint8(st16 >> 16)
						}
						a = qe
						shift = uint32(st16>>24) & 15
					} else {
						if a < qe {
							bit = uint8(st16&1) ^ 1
							nextIdx = uint8(st16 >> 16)
						} else {
							bit = uint8(st16 & 1)
							nextIdx = uint8(st16 >> 8)
						}
						shift = (2 - (a >> 30)) & 3
					}
					st16 = mqPackedStates[nextIdx]
					shift &= 15
					a <<= shift
					if shift <= ct {
						c <<= shift
						ct -= shift
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					} else {
						c, ct = mq.renormBytes(a, c, ct, shift)
						if mq.stdMode {
							cLimit = ^uint32(0)
						} else {
							cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
						}
					}
				} else {
					bit, st16, a, c, ct, cLimit = mq.decodeSlowStdReg(st16, a, c, ct)
				}
				mSlice[mCol+r] |= (-uint32(bit)) & bitMask
			}
		}
	}
	mq.a, mq.c, mq.ct, mq.cLimit = a, c, ct, cLimit
	mq.states[16] = st16
}

// decodeMRPFirstCol32 独立处理含首次细化样本的32位统一精度列，寄存器化持有cx14..16消除状态读写停顿与主循环溢出
// 入参: mq MQ解码器, mColOff 本列首行幅度偏移, pack 打包的待细化/首细化/有邻域掩码, bitMask 位平面掩码, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeMRPFirstCol32(mq *mqDecoder, mColOff, pack, bitMask uint32, a uint32, c uint64, ct, cLimit uint32) (uint32, uint64, uint32, uint32) {
	m := pack & 0xf
	firstRef := (pack >> 8) & 0xf
	hasNbr4 := (pack >> 16) & 0xf
	colMag := b.mag32[int(mColOff) : int(mColOff)+4]
	if firstRef == m && hasNbr4&m == m {
		st15 := mq.states[15]
		for m != 0 {
			r := bits.TrailingZeros32(m)
			m &= m - 1
			qe := uint32(st15 >> 32)
			a -= qe
			var bit uint8
			if a > cLimit {
				bit = uint8(st15 & 1)
			} else if cLimit != ^uint32(0) {
				var shift uint32
				var nextIdx uint8
				if uint32(c>>32) >= a {
					c -= uint64(a) << 32
					if a < qe {
						bit = uint8(st15 & 1)
						nextIdx = uint8(st15 >> 8)
					} else {
						bit = uint8(st15&1) ^ 1
						nextIdx = uint8(st15 >> 16)
					}
					a = qe
					shift = uint32(st15>>24) & 15
				} else {
					if a < qe {
						bit = uint8(st15&1) ^ 1
						nextIdx = uint8(st15 >> 16)
					} else {
						bit = uint8(st15 & 1)
						nextIdx = uint8(st15 >> 8)
					}
					shift = (2 - (a >> 30)) & 3
				}
				st15 = mqPackedStates[nextIdx]
				shift &= 15
				a <<= shift
				if shift <= ct {
					c <<= shift
					ct -= shift
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				} else {
					c, ct = mq.renormBytes(a, c, ct, shift)
					if mq.stdMode {
						cLimit = ^uint32(0)
					} else {
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					}
				}
			} else {
				bit, st15, a, c, ct, cLimit = mq.decodeSlowStdReg(st15, a, c, ct)
			}
			colMag[r] |= (-uint32(bit)) & bitMask
		}
		mq.states[15] = st15
		return a, c, ct, cLimit
	}
	if firstRef == m {
		st14, st15 := mq.states[14], mq.states[15]
		for m != 0 {
			r := bits.TrailingZeros32(m)
			m &= m - 1
			ur := uint(r) & 3
			hasN := hasNbr4&(uint32(1)<<ur) != 0
			st := st14
			if hasN {
				st = st15
			}
			qe := uint32(st >> 32)
			a -= qe
			var bit uint8
			if a > cLimit {
				bit = uint8(st & 1)
			} else if cLimit != ^uint32(0) {
				var shift uint32
				var nextIdx uint8
				if uint32(c>>32) >= a {
					c -= uint64(a) << 32
					if a < qe {
						bit = uint8(st & 1)
						nextIdx = uint8(st >> 8)
					} else {
						bit = uint8(st&1) ^ 1
						nextIdx = uint8(st >> 16)
					}
					a = qe
					shift = uint32(st>>24) & 15
				} else {
					if a < qe {
						bit = uint8(st&1) ^ 1
						nextIdx = uint8(st >> 16)
					} else {
						bit = uint8(st & 1)
						nextIdx = uint8(st >> 8)
					}
					shift = (2 - (a >> 30)) & 3
				}
				nextSt := mqPackedStates[nextIdx]
				if hasN {
					st15 = nextSt
				} else {
					st14 = nextSt
				}
				shift &= 15
				a <<= shift
				if shift <= ct {
					c <<= shift
					ct -= shift
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				} else {
					c, ct = mq.renormBytes(a, c, ct, shift)
					if mq.stdMode {
						cLimit = ^uint32(0)
					} else {
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					}
				}
			} else {
				var nextSt uint64
				bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
				if hasN {
					st15 = nextSt
				} else {
					st14 = nextSt
				}
			}
			colMag[r] |= (-uint32(bit)) & bitMask
		}
		mq.states[14], mq.states[15] = st14, st15
		return a, c, ct, cLimit
	}
	st14, st15, st16 := mq.states[14], mq.states[15], mq.states[16]
	for m != 0 {
		r := bits.TrailingZeros32(m)
		m &= m - 1
		ur := uint(r) & 3
		var st uint64
		kind := 2
		if firstRef&(uint32(1)<<ur) != 0 {
			if hasNbr4&(uint32(1)<<ur) != 0 {
				kind = 1
				st = st15
			} else {
				kind = 0
				st = st14
			}
		} else {
			st = st16
		}
		qe := uint32(st >> 32)
		a -= qe
		var bit uint8
		if a > cLimit {
			bit = uint8(st & 1)
		} else if cLimit != ^uint32(0) {
			var shift uint32
			var nextIdx uint8
			if uint32(c>>32) >= a {
				c -= uint64(a) << 32
				if a < qe {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				} else {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				}
				a = qe
				shift = uint32(st>>24) & 15
			} else {
				if a < qe {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				} else {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				}
				shift = (2 - (a >> 30)) & 3
			}
			nextSt := mqPackedStates[nextIdx]
			if kind == 2 {
				st16 = nextSt
			} else if kind == 1 {
				st15 = nextSt
			} else {
				st14 = nextSt
			}
			shift &= 15
			a <<= shift
			if shift <= ct {
				c <<= shift
				ct -= shift
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			} else {
				c, ct = mq.renormBytes(a, c, ct, shift)
				if mq.stdMode {
					cLimit = ^uint32(0)
				} else {
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				}
			}
		} else {
			var nextSt uint64
			bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
			if kind == 2 {
				st16 = nextSt
			} else if kind == 1 {
				st15 = nextSt
			} else {
				st14 = nextSt
			}
		}
		colMag[r] |= (-uint32(bit)) & bitMask
	}
	mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
	return a, c, ct, cLimit
}

// decodeMRPMQFast32 在无ROI非统一精度32位模式下通过纯st16热核与独立首细化核执行幅度细化遍并维护样本最低位平面
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQFast32(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return
	}
	cols := b.colStates
	mag32, lowest := b.mag32, b.lowest
	bitMask := uint32(1) << (uint(plane) & 31)
	low := uint8(plane)
	a, c, ct, cLimit := mq.a, mq.c, mq.ct, mq.cLimit
	st16 := mq.states[16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		mSlice := mag32[mStripe0 : mStripe0+(w<<2)]
		lSlice := lowest[mStripe0 : mStripe0+(w<<2)]
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			firstRef := m &^ (cM >> 24)
			if firstRef != 0 {
				lr := (sCols[x-1] | sCols[x+1]) & colSigMask
				m6 := cM & colSigMask
				hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
				sCols[x] = cM | (firstRef << 24)
				pack := m | (firstRef << 8) | (hasNbr4 << 16)
				if firstRef != m {
					mq.states[16] = st16
					a, c, ct, cLimit = b.decodeMRPFirstColFast32(mq, uint32(mStripe0+((x-1)<<2)), pack, uint32(plane), a, c, ct, cLimit)
					st16 = mq.states[16]
				} else {
					a, c, ct, cLimit = b.decodeMRPFirstColFast32(mq, uint32(mStripe0+((x-1)<<2)), pack, uint32(plane), a, c, ct, cLimit)
				}
				continue
			}
			mCol := (x - 1) << 2
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				qe := uint32(st16 >> 32)
				a -= qe
				var bit uint8
				if a > cLimit {
					bit = uint8(st16 & 1)
				} else if cLimit != ^uint32(0) {
					var shift uint32
					var nextIdx uint8
					if uint32(c>>32) >= a {
						c -= uint64(a) << 32
						if a < qe {
							bit = uint8(st16 & 1)
							nextIdx = uint8(st16 >> 8)
						} else {
							bit = uint8(st16&1) ^ 1
							nextIdx = uint8(st16 >> 16)
						}
						a = qe
						shift = uint32(st16>>24) & 15
					} else {
						if a < qe {
							bit = uint8(st16&1) ^ 1
							nextIdx = uint8(st16 >> 16)
						} else {
							bit = uint8(st16 & 1)
							nextIdx = uint8(st16 >> 8)
						}
						shift = (2 - (a >> 30)) & 3
					}
					st16 = mqPackedStates[nextIdx]
					shift &= 15
					a <<= shift
					if shift <= ct {
						c <<= shift
						ct -= shift
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					} else {
						c, ct = mq.renormBytes(a, c, ct, shift)
						if mq.stdMode {
							cLimit = ^uint32(0)
						} else {
							cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
						}
					}
				} else {
					bit, st16, a, c, ct, cLimit = mq.decodeSlowStdReg(st16, a, c, ct)
				}
				mi := mCol + r
				mSlice[mi] |= (-uint32(bit)) & bitMask
				lSlice[mi] = low
			}
		}
	}
	mq.a, mq.c, mq.ct, mq.cLimit = a, c, ct, cLimit
	mq.states[16] = st16
}

// decodeMRPFirstColFast32 独立处理无ROI非统一精度32位模式含首次细化样本的列并维护样本最低位平面
// 入参: mq MQ解码器, mColOff 本列首行幅度偏移, pack 打包的待细化/首细化/有邻域掩码, plane 位平面, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeMRPFirstColFast32(mq *mqDecoder, mColOff, pack, plane uint32, a uint32, c uint64, ct, cLimit uint32) (uint32, uint64, uint32, uint32) {
	m := pack & 0xf
	firstRef := (pack >> 8) & 0xf
	hasNbr4 := (pack >> 16) & 0xf
	colMag := b.mag32[int(mColOff) : int(mColOff)+4]
	colLow := b.lowest[int(mColOff) : int(mColOff)+4]
	bitMask := uint32(1) << (plane & 31)
	low := uint8(plane)
	if firstRef == m {
		st14, st15 := mq.states[14], mq.states[15]
		for m != 0 {
			r := bits.TrailingZeros32(m)
			m &= m - 1
			ur := uint(r) & 3
			hasN := hasNbr4&(uint32(1)<<ur) != 0
			st := st14
			if hasN {
				st = st15
			}
			qe := uint32(st >> 32)
			a -= qe
			var bit uint8
			if a > cLimit {
				bit = uint8(st & 1)
			} else if cLimit != ^uint32(0) {
				var shift uint32
				var nextIdx uint8
				if uint32(c>>32) >= a {
					c -= uint64(a) << 32
					if a < qe {
						bit = uint8(st & 1)
						nextIdx = uint8(st >> 8)
					} else {
						bit = uint8(st&1) ^ 1
						nextIdx = uint8(st >> 16)
					}
					a = qe
					shift = uint32(st>>24) & 15
				} else {
					if a < qe {
						bit = uint8(st&1) ^ 1
						nextIdx = uint8(st >> 16)
					} else {
						bit = uint8(st & 1)
						nextIdx = uint8(st >> 8)
					}
					shift = (2 - (a >> 30)) & 3
				}
				nextSt := mqPackedStates[nextIdx]
				if hasN {
					st15 = nextSt
				} else {
					st14 = nextSt
				}
				shift &= 15
				a <<= shift
				if shift <= ct {
					c <<= shift
					ct -= shift
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				} else {
					c, ct = mq.renormBytes(a, c, ct, shift)
					if mq.stdMode {
						cLimit = ^uint32(0)
					} else {
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					}
				}
			} else {
				var nextSt uint64
				bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
				if hasN {
					st15 = nextSt
				} else {
					st14 = nextSt
				}
			}
			colMag[r] |= (-uint32(bit)) & bitMask
			colLow[r] = low
		}
		mq.states[14], mq.states[15] = st14, st15
		return a, c, ct, cLimit
	}
	st14, st15, st16 := mq.states[14], mq.states[15], mq.states[16]
	for m != 0 {
		r := bits.TrailingZeros32(m)
		m &= m - 1
		ur := uint(r) & 3
		var st uint64
		kind := 2
		if firstRef&(uint32(1)<<ur) != 0 {
			if hasNbr4&(uint32(1)<<ur) != 0 {
				kind = 1
				st = st15
			} else {
				kind = 0
				st = st14
			}
		} else {
			st = st16
		}
		qe := uint32(st >> 32)
		a -= qe
		var bit uint8
		if a > cLimit {
			bit = uint8(st & 1)
		} else if cLimit != ^uint32(0) {
			var shift uint32
			var nextIdx uint8
			if uint32(c>>32) >= a {
				c -= uint64(a) << 32
				if a < qe {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				} else {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				}
				a = qe
				shift = uint32(st>>24) & 15
			} else {
				if a < qe {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				} else {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				}
				shift = (2 - (a >> 30)) & 3
			}
			nextSt := mqPackedStates[nextIdx]
			if kind == 2 {
				st16 = nextSt
			} else if kind == 1 {
				st15 = nextSt
			} else {
				st14 = nextSt
			}
			shift &= 15
			a <<= shift
			if shift <= ct {
				c <<= shift
				ct -= shift
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			} else {
				c, ct = mq.renormBytes(a, c, ct, shift)
				if mq.stdMode {
					cLimit = ^uint32(0)
				} else {
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				}
			}
		} else {
			var nextSt uint64
			bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
			if kind == 2 {
				st16 = nextSt
			} else if kind == 1 {
				st15 = nextSt
			} else {
				st14 = nextSt
			}
		}
		colMag[r] |= (-uint32(bit)) & bitMask
		colLow[r] = low
	}
	mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
	return a, c, ct, cLimit
}

// decodeMRPMQSlow 处理64位幅度或ROI模式下的MQ幅度细化遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQSlow(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	a, cLimit := mq.a, mq.cLimit
	st14, st15, st16 := mq.states[14], mq.states[15], mq.states[16]
	fast64 := b.roi == 0 && !b.use32 && plane < int(b.precision)
	mag64, lowest := b.magnitude, b.lowest
	bitMask := uint64(1) << (uint(plane) & 63)
	low := uint8(plane)
	writeLow := !b.uniformLow
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+colStride]
		_ = sCols[w+1]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			firstRef := m &^ (cM >> 24)
			var hasNbr4 uint32
			if firstRef != 0 {
				lr := (sCols[x-1] | sCols[x+1]) & colSigMask
				m6 := cM & colSigMask
				hasNbr4 = (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
				sCols[x] = cM | (firstRef << 24)
			}
			mCol := mStripe0 + ((x - 1) << 2)
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				ur := uint(r)
				var bit uint8
				if firstRef&(uint32(1)<<ur) == 0 {
					a -= uint32(st16 >> 32)
					if a > cLimit {
						bit = uint8(st16 & 1)
					} else {
						bit, st16, a, cLimit = mq.decodeSlowState(st16, a)
					}
				} else if hasNbr4&(uint32(1)<<ur) != 0 {
					a -= uint32(st15 >> 32)
					if a > cLimit {
						bit = uint8(st15 & 1)
					} else {
						bit, st15, a, cLimit = mq.decodeSlowState(st15, a)
					}
				} else {
					a -= uint32(st14 >> 32)
					if a > cLimit {
						bit = uint8(st14 & 1)
					} else {
						bit, st14, a, cLimit = mq.decodeSlowState(st14, a)
					}
				}
				mi := mCol + r
				if fast64 {
					if bit != 0 {
						mag64[mi] |= bitMask
					}
					if writeLow {
						lowest[mi] = low
					}
				} else {
					b.decodeStoreMagnitudeBit(mi, plane, bit)
				}
			}
		}
	}
	mq.a = a
	mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
}

// decodeMRPRaw 执行旁路解码端幅度细化遍，外提无ROI快速路径并跳过全零条带
// 入参: plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeMRPRaw(plane int, raw *rawBits) error {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	fast32 := b.roi == 0 && b.use32 && plane < int(b.precision)
	mag32, lowest := b.mag32, b.lowest
	bitMask := uint32(1) << (uint(plane) & 31)
	low := uint8(plane)
	writeLow := !b.uniformLow
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+colStride]
		_ = sCols[w+1]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			if firstRef := m &^ (cM >> 24); firstRef != 0 {
				sCols[x] = cM | (firstRef << 24)
			}
			mCol := mStripe0 + ((x - 1) << 2)
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				value, err := raw.bit()
				if err != nil {
					return err
				}
				mi := mCol + r
				if fast32 {
					if value != 0 {
						mag32[mi] |= bitMask
					}
					if writeLow {
						lowest[mi] = low
					}
				} else {
					b.decodeStoreMagnitudeBit(mi, plane, value)
				}
			}
		}
	}
	return nil
}

// decodeCUPMQ 执行解码端清理遍，按统一32位精度分发至专用精简内核并校验可选段标记
// 入参: plane 位平面, mq MQ解码器
// 返回: error 错误信息
func (b *codeBlock) decodeCUPMQ(plane int, mq *mqDecoder) error {
	if b.width <= 0 || b.width > 1024 {
		return nil
	}
	if b.uniformLow && b.use32 {
		b.decodeCUPMQUniform32(plane, mq)
	} else {
		b.decodeCUPMQSlow(plane, mq)
	}
	if b.style&CodeBlockSegmentation != 0 {
		var symbol uint8
		symbol, mq.a, mq.c, mq.ct, mq.cLimit = mq.decodeUniform4Reg(mq.a, mq.c, mq.ct, mq.cLimit)
		if symbol != 10 {
			return FormatError("code-block segmentation symbol")
		}
	}
	return nil
}

// decodeCUPMQUniform32 在统一最低精度32位模式下执行清理遍，分离满4行热循环与尾条带冷路径并支持条带列优先幅度与连续零列批跳
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeCUPMQUniform32(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	ctxTable := &blockContexts[b.orientation&3]
	vertCtx := t1VertSigCtx[b.orientation&3]
	vertBits := uint32(vertCtx[0])<<8 | uint32(vertCtx[1])<<16
	a, c, ct, cLimit := mq.a, mq.c, mq.ct, mq.cLimit
	st17 := mq.states[17]
	planeHi := uint64(plane) << 48
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		sFlag := b.stripeState[sIdx&255]
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		if b.stripeUnsig[sIdx&255] == 0 {
			if sFlag&stripeHasVisited != 0 {
				for x := 1; x <= w; x++ {
					sCols[x] &^= colVisMask
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
			}
			continue
		}
		mStripe0 := sIdx * (w << 2)
		if stripe+4 > h {
			a, c, ct, cLimit = b.decodeCUPMQTailUniform32(sBase, stripe, mStripe0, h-stripe, planeHi, ctxTable, mq, a, c, ct, cLimit)
			b.stripeState[sIdx&255] &^= stripeHasVisited
			continue
		}
		x := 1
		cL := uint32(0)
		if sFlag == 0 {
			for x <= w {
				qe := uint32(st17 >> 32)
				if st17&1 == 0 && a > cLimit {
					if avail := a - cLimit - 1; avail >= qe {
						step := 1
						if qe < 0x10000000 {
							step = min(w-x+1, int((uint64(avail>>16)*uint64(mqQeInv[(st17>>1)&63]))>>31))
						}
						a -= uint32(step) * qe
						x += step
						continue
					}
				}
				a -= qe
				var agg uint8
				if a > cLimit {
					agg = uint8(st17 & 1)
				} else {
					agg, st17, a, c, ct, cLimit = mq.decodeSlowStateReg(st17, a, c, ct, cLimit)
				}
				if agg != 0 {
					break
				}
				x++
			}
			if x > w {
				continue
			}
			var run int
			run, a, c, ct, cLimit = mq.decodeUniform2Reg(a, c, ct, cLimit)
			runPos := uint64(sBase+x) | uint64(stripe)<<16 | uint64(mStripe0+((x-1)<<2))<<32 | planeHi
			var cM uint32
			cM, a, c, ct, cLimit = b.decodeCUPRunColUniform32(mq, runPos, uint32(run)|vertBits, a, c, ct, cLimit)
			sCols[x] = cM
			cL = cM
			x++
		}
		if x <= w {
			cM := sCols[x]
			for x <= w {
				cR := sCols[x+1]
				if cM == 0 && (cL|cR)&colSigMask == 0 {
					qe := uint32(st17 >> 32)
					if st17&1 == 0 && a > cLimit {
						if avail := a - cLimit - 1; avail >= qe {
							a -= qe
							avail -= qe
							x++
							cL = 0
							cM = cR
							if cM == 0 {
								if qe <= avail>>2 {
									qe4 := qe << 2
									for x+4 <= w && avail >= qe4 && (sCols[x+1]|sCols[x+2]|sCols[x+3]|sCols[x+4]) == 0 {
										a -= qe4
										avail -= qe4
										x += 4
									}
								}
								for x <= w && avail >= qe {
									nextR := sCols[x+1]
									if nextR&colSigMask != 0 {
										break
									}
									a -= qe
									avail -= qe
									x++
									if nextR != 0 {
										cM = nextR
										break
									}
								}
							}
							continue
						}
					}
					a -= qe
					var agg uint8
					if a > cLimit {
						agg = uint8(st17 & 1)
					} else {
						agg, st17, a, c, ct, cLimit = mq.decodeSlowStateReg(st17, a, c, ct, cLimit)
					}
					if agg == 0 {
						cL, cM = 0, cR
						x++
						continue
					}
					var run int
					run, a, c, ct, cLimit = mq.decodeUniform2Reg(a, c, ct, cLimit)
					runPos := uint64(sBase+x) | uint64(stripe)<<16 | uint64(mStripe0+((x-1)<<2))<<32 | planeHi
					cM, a, c, ct, cLimit = b.decodeCUPRunColUniform32(mq, runPos, uint32(run)|vertBits, a, c, ct, cLimit)
					sCols[x] = cM
					cL, cM = cM, cR
					x++
					continue
				}
				mask := (^(cM>>1 | cM>>16)) & 0xf
				origCM := cM
				cM &^= colVisMask
				if mask != 0 {
					nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
					mCol := mStripe0 + ((x - 1) << 2)
					for mask != 0 {
						r := bits.TrailingZeros32(mask)
						mask &= mask - 1
						ur := uint(r)
						cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
						st := mq.states[cx]
						qe := uint32(st >> 32)
						a -= qe
						if a > cLimit {
							if st&1 == 0 {
								continue
							}
						} else if cLimit != ^uint32(0) {
							var shift uint32
							var bit uint8
							var nextIdx uint8
							if uint32(c>>32) >= a {
								c -= uint64(a) << 32
								if a < qe {
									bit = uint8(st & 1)
									nextIdx = uint8(st >> 8)
								} else {
									bit = uint8(st&1) ^ 1
									nextIdx = uint8(st >> 16)
								}
								a = qe
								shift = uint32(st>>24) & 15
							} else {
								if a < qe {
									bit = uint8(st&1) ^ 1
									nextIdx = uint8(st >> 16)
								} else {
									bit = uint8(st & 1)
									nextIdx = uint8(st >> 8)
								}
								shift = (2 - (a >> 30)) & 3
							}
							mq.states[cx] = mqPackedStates[nextIdx]
							shift &= 15
							a <<= shift
							if shift <= ct {
								c <<= shift
								ct -= shift
								cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
							} else {
								c, ct = mq.renormBytes(a, c, ct, shift)
								if mq.stdMode {
									cLimit = ^uint32(0)
								} else {
									cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
								}
							}
							if bit == 0 {
								continue
							}
						} else {
							var bit uint8
							var nextSt uint64
							bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
							mq.states[cx] = nextSt
							if bit == 0 {
								continue
							}
						}
						posInfo := uint64(sBase+x) | uint64(stripe+r)<<16 | uint64(mCol+r)<<32 | planeHi
						cM, a, c, ct, cLimit = b.decodeSignColUniform32(mq, cM, posInfo, a, c, ct, cLimit)
						if r < 3 {
							nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
						}
					}
				}
				if cM != origCM {
					sCols[x] = cM
				}
				cL, cM = cM, cR
				x++
			}
		}
		b.stripeState[sIdx&255] &^= stripeHasVisited
	}
	mq.states[17] = st17
	mq.a, mq.c, mq.ct, mq.cLimit = a, c, ct, cLimit
}

// decodeCUPMQTailUniform32 处理统一32位模式下不足4行的尾条带清理遍
// 入参: sBase 条带列基址, stripe 条带起始行, mStripe0 条带幅度首索引, rows 尾条带行数, planeHi 左移48位的位平面, ctxTable 显著性上下文表, mq MQ解码器, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeCUPMQTailUniform32(sBase, stripe, mStripe0, rows int, planeHi uint64, ctxTable *[256]uint8, mq *mqDecoder, a uint32, c uint64, ct, cLimit uint32) (uint32, uint64, uint32, uint32) {
	w := b.width
	sCols := b.colStates[sBase : sBase+w+2]
	rowMask4 := uint32((1 << uint(rows)) - 1)
	cL := uint32(0)
	cM := sCols[1]
	for x := 1; x <= w; x++ {
		cR := sCols[x+1]
		mask := (^(cM>>1 | cM>>16)) & rowMask4
		origCM := cM
		cM &^= colVisMask
		if mask != 0 {
			nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
			mCol := mStripe0 + ((x - 1) << 2)
			for mask != 0 {
				r := bits.TrailingZeros32(mask)
				mask &= mask - 1
				ur := uint(r)
				cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
				st := mq.states[cx]
				a -= uint32(st >> 32)
				if a > cLimit {
					if st&1 == 0 {
						continue
					}
				} else {
					var bit uint8
					bit, a, c, ct, cLimit = mq.decodeSlowCtxReg(cx, a, c, ct, cLimit)
					if bit == 0 {
						continue
					}
				}
				posInfo := uint64(sBase+x) | uint64(stripe+r)<<16 | uint64(mCol+r)<<32 | planeHi
				cM, a, c, ct, cLimit = b.decodeSignColUniform32(mq, cM, posInfo, a, c, ct, cLimit)
				if r+1 < rows {
					nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
				}
			}
		}
		if cM != origCM {
			sCols[x] = cM
		}
		cL, cM = cM, cR
	}
	return a, c, ct, cLimit
}

// decodeCUPMQSlow 在通用精度或ROI模式下执行解码端清理遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeCUPMQSlow(plane int, mq *mqDecoder) {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	ctxTable := &blockContexts[b.orientation&3]
	vertCtx := t1VertSigCtx[b.orientation&3]
	a, c, ct, cLimit := mq.a, mq.c, mq.ct, mq.cLimit
	st17 := mq.states[17]
	bitMask := uint32(1) << (uint(plane) & 31)
	planeHi := uint64(plane) << 48
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		sFlag := b.stripeState[sIdx&255]
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		if b.stripeUnsig[sIdx&255] == 0 {
			if sFlag&stripeHasVisited != 0 {
				for x := 1; x <= w; x++ {
					sCols[x] &^= colVisMask
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
			}
			continue
		}
		mStripe0 := sIdx * (w << 2)
		if stripe+4 > h {
			rows := h - stripe
			rowMask4 := uint32((1 << uint(rows)) - 1)
			cL := uint32(0)
			cM := sCols[1]
			for x := 1; x <= w; x++ {
				cR := sCols[x+1]
				mask := (^(cM>>1 | cM>>16)) & rowMask4
				origCM := cM
				cM &^= colVisMask
				if mask != 0 {
					nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
					mCol := mStripe0 + ((x - 1) << 2)
					for mask != 0 {
						r := bits.TrailingZeros32(mask)
						mask &= mask - 1
						ur := uint(r)
						cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
						st := mq.states[cx]
						a -= uint32(st >> 32)
						if a > cLimit {
							if st&1 == 0 {
								continue
							}
						} else {
							var bit uint8
							bit, a, c, ct, cLimit = mq.decodeSlowCtxReg(cx, a, c, ct, cLimit)
							if bit == 0 {
								continue
							}
						}
						posInfo := uint64(sBase+x) | uint64(stripe+r)<<16 | uint64(mCol+r)<<32 | planeHi
						cM, a, c, ct, cLimit = b.decodeSignCol(mq, cM, posInfo, a, c, ct, cLimit)
						if r+1 < rows {
							nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
						}
					}
				}
				if cM != origCM {
					sCols[x] = cM
				}
				cL, cM = cM, cR
			}
			b.stripeState[sIdx&255] &^= stripeHasVisited
			continue
		}
		x := 1
		cL := uint32(0)
		if sFlag == 0 {
			for x <= w {
				qe := uint32(st17 >> 32)
				if st17&1 == 0 && a > cLimit {
					if avail := a - cLimit - 1; avail >= qe {
						step := 1
						if qe < 0x10000000 {
							step = min(w-x+1, int((uint64(avail>>16)*uint64(mqQeInv[(st17>>1)&63]))>>31))
						}
						a -= uint32(step) * qe
						x += step
						continue
					}
				}
				a -= qe
				var agg uint8
				if a > cLimit {
					agg = uint8(st17 & 1)
				} else {
					agg, st17, a, c, ct, cLimit = mq.decodeSlowStateReg(st17, a, c, ct, cLimit)
				}
				if agg != 0 {
					break
				}
				x++
			}
			if x > w {
				continue
			}
			var run int
			run, a, c, ct, cLimit = mq.decodeUniform2Reg(a, c, ct, cLimit)
			var cM uint32
			cM, a, c, ct, cLimit = b.decodeCUPRunCol(sBase, x, stripe, mStripe0, run, plane, bitMask, false, vertCtx, mq, a, c, ct, cLimit)
			sCols[x] = cM
			cL = cM
			x++
		}
		if x <= w {
			cM := sCols[x]
			for x <= w {
				cR := sCols[x+1]
				if cM == 0 && (cL|cR)&colSigMask == 0 {
					qe := uint32(st17 >> 32)
					if st17&1 == 0 && a > cLimit {
						if avail := a - cLimit - 1; avail >= qe {
							a -= qe
							avail -= qe
							x++
							cL = 0
							cM = cR
							if cM == 0 {
								if qe <= avail>>2 {
									qe4 := qe << 2
									for x+4 <= w && avail >= qe4 && (sCols[x+1]|sCols[x+2]|sCols[x+3]|sCols[x+4]) == 0 {
										a -= qe4
										avail -= qe4
										x += 4
									}
								}
								for x <= w && avail >= qe {
									nextR := sCols[x+1]
									if nextR&colSigMask != 0 {
										break
									}
									a -= qe
									avail -= qe
									x++
									if nextR != 0 {
										cM = nextR
										break
									}
								}
							}
							continue
						}
					}
					a -= qe
					var agg uint8
					if a > cLimit {
						agg = uint8(st17 & 1)
					} else {
						agg, st17, a, c, ct, cLimit = mq.decodeSlowStateReg(st17, a, c, ct, cLimit)
					}
					if agg == 0 {
						cL, cM = 0, cR
						x++
						continue
					}
					var run int
					run, a, c, ct, cLimit = mq.decodeUniform2Reg(a, c, ct, cLimit)
					cM, a, c, ct, cLimit = b.decodeCUPRunCol(sBase, x, stripe, mStripe0, run, plane, bitMask, false, vertCtx, mq, a, c, ct, cLimit)
					sCols[x] = cM
					cL, cM = cM, cR
					x++
					continue
				}
				mask := (^(cM>>1 | cM>>16)) & 0xf
				origCM := cM
				cM &^= colVisMask
				if mask != 0 {
					nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
					mCol := mStripe0 + ((x - 1) << 2)
					for mask != 0 {
						r := bits.TrailingZeros32(mask)
						mask &= mask - 1
						ur := uint(r)
						cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
						st := mq.states[cx]
						qe := uint32(st >> 32)
						a -= qe
						if a > cLimit {
							if st&1 == 0 {
								continue
							}
						} else if cLimit != ^uint32(0) {
							var shift uint32
							var bit uint8
							var nextIdx uint8
							if uint32(c>>32) >= a {
								c -= uint64(a) << 32
								if a < qe {
									bit = uint8(st & 1)
									nextIdx = uint8(st >> 8)
								} else {
									bit = uint8(st&1) ^ 1
									nextIdx = uint8(st >> 16)
								}
								a = qe
								shift = uint32(st>>24) & 15
							} else {
								if a < qe {
									bit = uint8(st&1) ^ 1
									nextIdx = uint8(st >> 16)
								} else {
									bit = uint8(st & 1)
									nextIdx = uint8(st >> 8)
								}
								shift = (2 - (a >> 30)) & 3
							}
							mq.states[cx] = mqPackedStates[nextIdx]
							shift &= 15
							a <<= shift
							if shift <= ct {
								c <<= shift
								ct -= shift
								cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
							} else {
								c, ct = mq.renormBytes(a, c, ct, shift)
								if mq.stdMode {
									cLimit = ^uint32(0)
								} else {
									cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
								}
							}
							if bit == 0 {
								continue
							}
						} else {
							var bit uint8
							var nextSt uint64
							bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
							mq.states[cx] = nextSt
							if bit == 0 {
								continue
							}
						}
						posInfo := uint64(sBase+x) | uint64(stripe+r)<<16 | uint64(mCol+r)<<32 | planeHi
						cM, a, c, ct, cLimit = b.decodeSignCol(mq, cM, posInfo, a, c, ct, cLimit)
						if r < 3 {
							nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
						}
					}
				}
				if cM != origCM {
					sCols[x] = cM
				}
				cL, cM = cM, cR
				x++
			}
		}
		b.stripeState[sIdx&255] &^= stripeHasVisited
	}
	mq.states[17] = st17
	mq.a, mq.c, mq.ct, mq.cLimit = a, c, ct, cLimit
}

// decodeCUPRunColUniform32 通过8全寄存器参数处理统一32位模式清理遍聚合游程命中列
// 入参: mq MQ解码器, posInfo 打包的列位/条带起始行/幅度列首/位平面, runVert 打包的首显著行号与仅北邻上下文对, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 更新后的列状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeCUPRunColUniform32(mq *mqDecoder, posInfo uint64, runVert uint32, a uint32, c uint64, ct, cLimit uint32) (uint32, uint32, uint64, uint32, uint32) {
	colPos := uint64(posInfo & 0xffff)
	stripe := int((posInfo >> 16) & 0xffff)
	mCol0 := int((posInfo >> 32) & 0xffff)
	planeHi := posInfo & (uint64(0xffff) << 48)
	bitMask := uint32(1) << (uint(posInfo>>48) & 31)
	run := int(runVert & 3)
	v0 := int((runVert >> 8) & 15)
	v1 := int((runVert >> 16) & 15)
	st9 := mq.states[9]
	qe9 := uint32(st9 >> 32)
	a -= qe9
	var sym uint8
	if a > cLimit {
		sym = uint8(st9 & 1)
	} else if cLimit != ^uint32(0) {
		var shift uint32
		var nextIdx uint8
		if uint32(c>>32) >= a {
			c -= uint64(a) << 32
			if a < qe9 {
				sym = uint8(st9 & 1)
				nextIdx = uint8(st9 >> 8)
			} else {
				sym = uint8(st9&1) ^ 1
				nextIdx = uint8(st9 >> 16)
			}
			a = qe9
			shift = uint32(st9>>24) & 15
		} else {
			if a < qe9 {
				sym = uint8(st9&1) ^ 1
				nextIdx = uint8(st9 >> 16)
			} else {
				sym = uint8(st9 & 1)
				nextIdx = uint8(st9 >> 8)
			}
			shift = (2 - (a >> 30)) & 3
		}
		mq.states[9] = mqPackedStates[nextIdx]
		shift &= 15
		a <<= shift
		if shift <= ct {
			c <<= shift
			ct -= shift
			cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
		} else {
			c, ct = mq.renormBytes(a, c, ct, shift)
			if mq.stdMode {
				cLimit = ^uint32(0)
			} else {
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			}
		}
	} else {
		var nextSt uint64
		sym, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st9, a, c, ct)
		mq.states[9] = nextSt
	}
	neg := uint32(sym)
	uRun := uint(run) & 3
	cM := (uint32(1) << (uRun + 1)) | (neg << (uRun + 9))
	cols := b.colStates
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	yRun := stripe + run
	b.rowSig[(yRun>>6)&15] |= uint64(1) << (uint(yRun) & 63)
	b.mag32[mCol0+run] = bitMask
	sIdx := stripe >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (run+1)&2 == 0 {
		if run == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				cols[int(colPos)-b.colStride] |= colDnSigBit | (neg << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if yRun+1 < b.height {
			cols[int(colPos)+b.colStride] |= colUpSigBit | (neg << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	for r := run + 1; r < 4; r++ {
		ur := uint(r) & 3
		north := (cM >> ur) & 1
		cx := v0
		if north != 0 {
			cx = v1
		}
		st := mq.states[cx]
		qe := uint32(st >> 32)
		a -= qe
		if a > cLimit {
			if st&1 == 0 {
				continue
			}
		} else if cLimit != ^uint32(0) {
			var shift uint32
			var bit uint8
			var nextIdx uint8
			if uint32(c>>32) >= a {
				c -= uint64(a) << 32
				if a < qe {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				} else {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				}
				a = qe
				shift = uint32(st>>24) & 15
			} else {
				if a < qe {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				} else {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				}
				shift = (2 - (a >> 30)) & 3
			}
			mq.states[cx] = mqPackedStates[nextIdx]
			shift &= 15
			a <<= shift
			if shift <= ct {
				c <<= shift
				ct -= shift
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			} else {
				c, ct = mq.renormBytes(a, c, ct, shift)
				if mq.stdMode {
					cLimit = ^uint32(0)
				} else {
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				}
			}
			if bit == 0 {
				continue
			}
		} else {
			var bit uint8
			var nextSt uint64
			bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
			mq.states[cx] = nextSt
			if bit == 0 {
				continue
			}
		}
		cxXor := uint32(9)
		if north != 0 {
			cxXor = 10 | (((cM >> (ur + 8)) & 1) << 4)
		}
		signPos := colPos | uint64(stripe+r)<<16 | uint64(mCol0+r)<<32 | planeHi
		cM, a, c, ct, cLimit = b.decodeSignColKnownUniform32(mq, cM, signPos, cxXor, a, c, ct, cLimit)
	}
	return cM, a, c, ct, cLimit
}

// decodeSignColKnownUniform32 通过9全寄存器参数按已知符号上下文解码统一32位样本符号并更新列打包状态
// 入参: mq MQ解码器, cM 本列状态, posInfo 打包的列位/纵坐标/幅度索引/位平面, cxXor 低4位上下文与第4位预测位, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeSignColKnownUniform32(mq *mqDecoder, cM uint32, posInfo uint64, cxXor uint32, a uint32, c uint64, ct, cLimit uint32) (uint32, uint32, uint64, uint32, uint32) {
	colPos := int(posInfo & 0xffff)
	y := int((posInfo >> 16) & 0xffff)
	mi := int((posInfo >> 32) & 0xffff)
	bitMask := uint32(1) << (uint(posInfo>>48) & 31)
	cx := int(cxXor & 15)
	st := mq.states[cx]
	qe := uint32(st >> 32)
	a -= qe
	var sym uint8
	if a > cLimit {
		sym = uint8(st & 1)
	} else if cLimit != ^uint32(0) {
		var shift uint32
		var nextIdx uint8
		if uint32(c>>32) >= a {
			c -= uint64(a) << 32
			if a < qe {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			} else {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			}
			a = qe
			shift = uint32(st>>24) & 15
		} else {
			if a < qe {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			} else {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			}
			shift = (2 - (a >> 30)) & 3
		}
		mq.states[cx] = mqPackedStates[nextIdx]
		shift &= 15
		a <<= shift
		if shift <= ct {
			c <<= shift
			ct -= shift
			cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
		} else {
			c, ct = mq.renormBytes(a, c, ct, shift)
			if mq.stdMode {
				cLimit = ^uint32(0)
			} else {
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			}
		}
	} else {
		var nextSt uint64
		sym, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
		mq.states[cx] = nextSt
	}
	negative := uint32(sym) ^ ((cxXor >> 4) & 1)
	r := y & 3
	ur := uint(r) & 3
	cM |= (uint32(1) << (ur + 1)) | (negative << (ur + 9))
	cols := b.colStates
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	b.mag32[mi] = bitMask
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				cols[colPos-b.colStride] |= colDnSigBit | (negative << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			cols[colPos+b.colStride] |= colUpSigBit | (negative << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM, a, c, ct, cLimit
}

// decodeCUPRunCol 处理清理遍聚合游程命中列的符号与剩余行显著性解码，左右与南邻均恒零
// 入参: sBase 当前条带列基址, x 从1起始的列索引, stripe 条带起始行, mStripe0 条带幅度首索引, run 首个显著行号, plane 位平面, bitMask 位平面掩码, fastUniform 是否统一32位快路, vertCtx 仅北邻上下文表, mq MQ解码器, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 更新后的列状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeCUPRunCol(sBase, x, stripe, mStripe0, run, plane int, bitMask uint32, fastUniform bool, vertCtx [2]uint8, mq *mqDecoder, a uint32, c uint64, ct, cLimit uint32) (uint32, uint32, uint64, uint32, uint32) {
	mCol := mStripe0 + ((x - 1) << 2)
	cM, a, c, ct, cLimit := b.decodeSignColKnownCtx(0, sBase, x, stripe+run, run, mCol+run, plane, bitMask, fastUniform, 9, 0, mq, a, c, ct, cLimit)
	for r := run + 1; r < 4; r++ {
		ur := uint(r)
		north := (cM >> ur) & 1
		cx := int(vertCtx[north])
		st := mq.states[cx]
		qe := uint32(st >> 32)
		a -= qe
		if a > cLimit {
			if st&1 == 0 {
				continue
			}
		} else if cLimit != ^uint32(0) {
			var shift uint32
			var bit uint8
			var nextIdx uint8
			if uint32(c>>32) >= a {
				c -= uint64(a) << 32
				if a < qe {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				} else {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				}
				a = qe
				shift = uint32(st>>24) & 15
			} else {
				if a < qe {
					bit = uint8(st&1) ^ 1
					nextIdx = uint8(st >> 16)
				} else {
					bit = uint8(st & 1)
					nextIdx = uint8(st >> 8)
				}
				shift = (2 - (a >> 30)) & 3
			}
			mq.states[cx] = mqPackedStates[nextIdx]
			shift &= 15
			a <<= shift
			if shift <= ct {
				c <<= shift
				ct -= shift
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			} else {
				c, ct = mq.renormBytes(a, c, ct, shift)
				if mq.stdMode {
					cLimit = ^uint32(0)
				} else {
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				}
			}
			if bit == 0 {
				continue
			}
		} else {
			var bit uint8
			var nextSt uint64
			bit, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
			mq.states[cx] = nextSt
			if bit == 0 {
				continue
			}
		}
		signCx := 9
		var xorBit uint8
		if north != 0 {
			signCx = 10
			xorBit = uint8((cM >> (ur + 8)) & 1)
		}
		cM, a, c, ct, cLimit = b.decodeSignColKnownCtx(cM, sBase, x, stripe+r, r, mCol+r, plane, bitMask, fastUniform, signCx, xorBit, mq, a, c, ct, cLimit)
	}
	return cM, a, c, ct, cLimit
}

// encodeSPPMQ 执行标准MQ编码端显著性传播遍，按位宽与ROI分发至32位列打包专用内核
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	if b.roi == 0 && b.use32 {
		return b.encodeSPPMQFast32(plane, mq, needRates), 0
	}
	return b.encodeSPPMQSlow(plane, mq, needRates)
}

// encodeSPPMQFast32 在无ROI 32位模式下使用32位列打包状态、条带列优先幅度与64位打包MQ状态执行显著性传播遍
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量
func (b *codeBlock) encodeSPPMQFast32(plane int, mq *mqEncoder, needRates bool) float64 {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return 0
	}
	cols := b.colStates
	mag32 := b.mag32
	ctxTable := &blockContexts[b.orientation&3]
	shift := uint(plane) & 31
	reconF := float64(1)
	if plane > 0 {
		reconF = float64((uint64(1) << shift) | (uint64(1) << (shift - 1)))
	}
	var dBase float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		mSlice := mag32[mStripe0 : mStripe0+(w<<2)]
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			l6 := cL & colSigMask
			m6 := cM & colSigMask
			r6 := cR & colSigMask
			lr := l6 | r6
			if lr|m6 == 0 {
				cL, cM = cM, cR
				continue
			}
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			cand := hasNbr4 &^ ((m6 >> 1) & 0xf) & rowMask4
			if cand == 0 {
				cL, cM = cM, cR
				continue
			}
			cM |= cand << 16
			nbr32 := t1NbrLeftLUT[l6] | t1NbrMidLUT[m6] | t1NbrRightLUT[r6]
			mCol := (x - 1) << 2
			for cand != 0 {
				r := bits.TrailingZeros32(cand)
				cand &= cand - 1
				ur := uint(r)
				mag := mSlice[mCol+r]
				value := uint8((mag >> shift) & 1)
				cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
				st := mq.states[cx]
				qe := uint32(st >> 48)
				na := a - qe
				if value == uint8(st&1) && na >= 0x8000 {
					a = na
					c += qe
				} else {
					var nextSt uint64
					nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
					mq.states[cx] = nextSt
				}
				if value != 0 {
					cM, a, c, ct = b.encodeSignColFast32(cL, cM, cR, sBase+x, stripe+r, mag, reconF, mq, a, c, ct, needRates, &dBase)
					if r+1 < rows {
						nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
						if cM&(uint32(1)<<(ur+2)) == 0 {
							cand |= uint32(1) << (ur + 1)
							cM |= uint32(1) << (17 + ur)
						}
					}
				}
			}
			sCols[x] = cM
			cL, cM = cM, cR
		}
	}
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	return dBase
}

// encodeSPPMQSlow 在通用精度或ROI模式下使用32位列打包状态执行MQ编码端显著性传播遍
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPMQSlow(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return 0, 0
	}
	cols := b.colStates
	ctxTable := &blockContexts[b.orientation&3]
	var dBase, dROI float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			l6 := cL & colSigMask
			m6 := cM & colSigMask
			r6 := cR & colSigMask
			lr := l6 | r6
			if lr|m6 == 0 {
				cL, cM = cM, cR
				continue
			}
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			cand := hasNbr4 &^ ((m6 >> 1) & 0xf) & rowMask4
			if cand == 0 {
				cL, cM = cM, cR
				continue
			}
			cM |= cand << 16
			nbr32 := t1NbrLeftLUT[l6] | t1NbrMidLUT[m6] | t1NbrRightLUT[r6]
			mCol := mStripe0 + ((x - 1) << 2)
			for cand != 0 {
				r := bits.TrailingZeros32(cand)
				cand &= cand - 1
				ur := uint(r)
				mi := mCol + r
				value := b.magnitudeBit(mi, plane)
				cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
				st := mq.states[cx]
				qe := uint32(st >> 48)
				na := a - qe
				if value == uint8(st&1) && na >= 0x8000 {
					a = na
					c += qe
				} else {
					var nextSt uint64
					nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
					mq.states[cx] = nextSt
				}
				if value != 0 {
					cM, a, c, ct = b.encodeSignCol(cL, cM, cR, sBase+x, stripe+r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
					if r+1 < rows {
						nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
						if cM&(uint32(1)<<(ur+2)) == 0 {
							cand |= uint32(1) << (ur + 1)
							cM |= uint32(1) << (17 + ur)
						}
					}
				}
			}
			sCols[x] = cM
			cL, cM = cM, cR
		}
	}
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	return dBase, dROI
}

// encodeSPPRaw 使用32位列打包状态执行旁路编码端显著性传播遍并按需累计失真变化量
// 入参: plane 位平面, writer 旁路位流写入器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPRaw(plane int, writer *packetWriter, needRates bool) (float64, float64) {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	var dBase, dROI float64
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+colStride]
		_ = sCols[w+1]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			l6 := cL & colSigMask
			m6 := cM & colSigMask
			r6 := cR & colSigMask
			lr := l6 | r6
			if lr|m6 == 0 {
				cL, cM = cM, cR
				continue
			}
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			cand := hasNbr4 &^ ((m6 >> 1) & 0xf) & rowMask4
			if cand == 0 {
				cL, cM = cM, cR
				continue
			}
			cM |= cand << 16
			mCol := mStripe0 + ((x - 1) << 2)
			for cand != 0 {
				r := bits.TrailingZeros32(cand)
				cand &= cand - 1
				ur := uint(r)
				mi := mCol + r
				value := b.magnitudeBit(mi, plane)
				writer.bit(value)
				if value != 0 {
					cM = b.encodeSignColRaw(cM, sBase+x, stripe+r, mi, plane, writer, needRates, &dBase, &dROI)
					if r+1 < rows && cM&(uint32(1)<<(ur+2)) == 0 {
						cand |= uint32(1) << (ur + 1)
						cM |= uint32(1) << (17 + ur)
					}
				}
			}
			sCols[x] = cM
			cL, cM = cM, cR
		}
	}
	return dBase, dROI
}

// encodeMRPMQ 执行标准MQ编码端幅度细化遍，按位宽与率失真需求分发至32位列打包专用内核
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	if b.roi == 0 && b.use32 {
		if !needRates {
			b.encodeMRPMQFast32NoRates(plane, mq)
			return 0, 0
		}
		return b.encodeMRPMQFast32Rates(plane, mq), 0
	}
	return b.encodeMRPMQSlow(plane, mq, needRates)
}

// encodeMRPMQFast32NoRates 在无率失真32位模式下使用32位列打包与64位st16寄存器快核执行幅度细化遍
// 入参: plane 位平面, mq MQ编码器
func (b *codeBlock) encodeMRPMQFast32NoRates(plane int, mq *mqEncoder) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return
	}
	cols := b.colStates
	mag32 := b.mag32
	shift := uint(plane) & 31
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	st16 := mq.states[16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		mSlice := mag32[mStripe0 : mStripe0+(w<<2)]
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			mCol := (x - 1) << 2
			firstRef := m &^ (cM >> 24)
			if firstRef == 0 {
				if m == 0xf {
					colMag := mSlice[mCol : mCol+4]
					for r := range 4 {
						value := uint8((colMag[r] >> shift) & 1)
						qe := uint32(st16 >> 48)
						na := a - qe
						if value == uint8(st16&1) && na >= 0x8000 {
							a = na
							c += qe
						} else {
							st16, a, c, ct = mq.encodeSlowStateReg(value, st16, na, c, ct)
						}
					}
					continue
				}
				for m != 0 {
					r := bits.TrailingZeros32(m)
					m &= m - 1
					value := uint8((mSlice[mCol+r] >> shift) & 1)
					qe := uint32(st16 >> 48)
					na := a - qe
					if value == uint8(st16&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st16, a, c, ct = mq.encodeSlowStateReg(value, st16, na, c, ct)
					}
				}
				continue
			}
			lr := (sCols[x-1] | sCols[x+1]) & colSigMask
			m6 := cM & colSigMask
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			sCols[x] = cM | (firstRef << 24)
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				ur := uint(r)
				value := uint8((mSlice[mCol+r] >> shift) & 1)
				if firstRef&(uint32(1)<<ur) == 0 {
					qe := uint32(st16 >> 48)
					na := a - qe
					if value == uint8(st16&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st16, a, c, ct = mq.encodeSlowStateReg(value, st16, na, c, ct)
					}
					continue
				}
				cx := 14
				if hasNbr4&(uint32(1)<<ur) != 0 {
					cx = 15
				}
				st := mq.states[cx]
				qe := uint32(st >> 48)
				na := a - qe
				if value == uint8(st&1) && na >= 0x8000 {
					a = na
					c += qe
				} else {
					var nextSt uint64
					nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
					mq.states[cx] = nextSt
				}
			}
		}
	}
	mq.states[16] = st16
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
}

// encodeMRPMQFast32Rates 在带率失真32位模式下使用32位列打包与64位st16寄存器快核执行幅度细化遍
// 入参: plane 位平面, mq MQ编码器
// 返回: float64 失真变化量
func (b *codeBlock) encodeMRPMQFast32Rates(plane int, mq *mqEncoder) float64 {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return 0
	}
	cols := b.colStates
	mag32 := b.mag32
	shift := uint(plane) & 31
	lowMask := (uint32(1) << shift) - 1
	stepF := float64(uint64(1) << shift)
	stepSub := [2]float64{stepF, 0}
	var halfF float64
	if plane > 0 {
		halfF = float64(uint64(1) << (shift - 1))
	}
	var dBase float64
	zeroCount := 0
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	st16 := mq.states[16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		mStripe0 := sIdx * (w << 2)
		mSlice := mag32[mStripe0 : mStripe0+(w<<2)]
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			mCol := (x - 1) << 2
			firstRef := m &^ (cM >> 24)
			if firstRef == 0 {
				for m != 0 {
					r := bits.TrailingZeros32(m)
					m &= m - 1
					mag := mSlice[mCol+r]
					value := uint8((mag >> shift) & 1)
					qe := uint32(st16 >> 48)
					na := a - qe
					if value == uint8(st16&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st16, a, c, ct = mq.encodeSlowStateReg(value, st16, na, c, ct)
					}
					if plane == 0 {
						zeroCount += int(value ^ 1)
					} else {
						rVal := float64(mag & lowMask)
						eOld := rVal - stepSub[value&1]
						eNew := rVal - halfF
						dBase += (eNew - eOld) * (eNew + eOld)
					}
				}
				continue
			}
			lr := (sCols[x-1] | sCols[x+1]) & colSigMask
			m6 := cM & colSigMask
			hasNbr4 := (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
			sCols[x] = cM | (firstRef << 24)
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				ur := uint(r)
				mag := mSlice[mCol+r]
				value := uint8((mag >> shift) & 1)
				if firstRef&(uint32(1)<<ur) == 0 {
					qe := uint32(st16 >> 48)
					na := a - qe
					if value == uint8(st16&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st16, a, c, ct = mq.encodeSlowStateReg(value, st16, na, c, ct)
					}
				} else {
					cx := 14
					if hasNbr4&(uint32(1)<<ur) != 0 {
						cx = 15
					}
					st := mq.states[cx]
					qe := uint32(st >> 48)
					na := a - qe
					if value == uint8(st&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						var nextSt uint64
						nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
						mq.states[cx] = nextSt
					}
				}
				if plane == 0 {
					zeroCount += int(value ^ 1)
				} else {
					rVal := float64(mag & lowMask)
					eOld := rVal - stepSub[value&1]
					eNew := rVal - halfF
					dBase += (eNew - eOld) * (eNew + eOld)
				}
			}
		}
	}
	mq.states[16] = st16
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	if plane == 0 {
		return -float64(zeroCount)
	}
	return dBase
}

// encodeMRPMQSlow 在ROI或64位幅度模式下使用32位列打包状态执行MQ编码端幅度细化遍
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPMQSlow(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	var dBase, dROI float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	st14, st15, st16 := mq.states[14], mq.states[15], mq.states[16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+colStride]
		_ = sCols[w+1]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			firstRef := m &^ (cM >> 24)
			var hasNbr4 uint32
			if firstRef != 0 {
				lr := (sCols[x-1] | sCols[x+1]) & colSigMask
				m6 := cM & colSigMask
				hasNbr4 = (lr | (lr >> 1) | (lr >> 2) | m6 | (m6 >> 2)) & 0xf
				sCols[x] = cM | (firstRef << 24)
			}
			mCol := mStripe0 + ((x - 1) << 2)
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				ur := uint(r)
				mi := mCol + r
				value := b.magnitudeBit(mi, plane)
				if firstRef&(uint32(1)<<ur) == 0 {
					qe := uint32(st16 >> 48)
					na := a - qe
					if value == uint8(st16&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st16, a, c, ct = mq.encodeSlowStateReg(value, st16, na, c, ct)
					}
				} else if hasNbr4&(uint32(1)<<ur) != 0 {
					qe := uint32(st15 >> 48)
					na := a - qe
					if value == uint8(st15&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st15, a, c, ct = mq.encodeSlowStateReg(value, st15, na, c, ct)
					}
				} else {
					qe := uint32(st14 >> 48)
					na := a - qe
					if value == uint8(st14&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st14, a, c, ct = mq.encodeSlowStateReg(value, st14, na, c, ct)
					}
				}
				if needRates {
					b.addRefineDelta(mi, plane, value, &dBase, &dROI)
				}
			}
		}
	}
	mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	return dBase, dROI
}

// encodeMRPRaw 使用32位列打包状态执行旁路编码端幅度细化遍并按需累计失真变化量
// 入参: plane 位平面, writer 旁路位流写入器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPRaw(plane int, writer *packetWriter, needRates bool) (float64, float64) {
	w, h, colStride := b.width, b.height, b.colStride
	cols := b.colStates
	var dBase, dROI float64
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+colStride]
		_ = sCols[w+1]
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		rowMask4 := uint32((1 << uint(rows)) - 1)
		for x := 1; x <= w; x++ {
			cM := sCols[x]
			m := ((cM >> 1) &^ (cM >> 16)) & rowMask4
			if m == 0 {
				continue
			}
			if firstRef := m &^ (cM >> 24); firstRef != 0 {
				sCols[x] = cM | (firstRef << 24)
			}
			mCol := mStripe0 + ((x - 1) << 2)
			for m != 0 {
				r := bits.TrailingZeros32(m)
				m &= m - 1
				mi := mCol + r
				value := b.magnitudeBit(mi, plane)
				writer.bit(value)
				if needRates {
					b.addRefineDelta(mi, plane, value, &dBase, &dROI)
				}
			}
		}
	}
	return dBase, dROI
}

// encodeCUPMQ 使用32位列打包状态、条带列优先幅度与64位打包MQ状态执行编码端清理遍并按需累计失真变化量
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeCUPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, colStride := b.width, b.height, b.colStride
	if w <= 0 || w > 1024 {
		return 0, 0
	}
	cols := b.colStates
	ctxTable := &blockContexts[b.orientation&3]
	vertCtx := t1VertSigCtx[b.orientation&3]
	var dBase, dROI float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	st17 := mq.states[17]
	fast32 := b.roi == 0 && b.use32
	mag32 := b.mag32
	shift := uint(plane) & 31
	bitMask32 := uint32(1) << shift
	reconF := float64(1)
	if plane > 0 {
		reconF = float64((uint64(1) << shift) | (uint64(1) << (shift - 1)))
	}
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		sFlag := b.stripeState[sIdx&255]
		sBase := sIdx * colStride
		sCols := cols[sBase : sBase+w+2]
		if b.stripeUnsig[sIdx&255] == 0 {
			if sFlag&stripeHasVisited != 0 {
				for x := 1; x <= w; x++ {
					sCols[x] &^= colVisMask
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
			}
			continue
		}
		mStripe0 := sIdx * (w << 2)
		rows := min(4, h-stripe)
		if rows == 4 {
			if fast32 {
				if sFlag == 0 && b.stripeOr32Valid && b.stripeOr32[sIdx&255]&bitMask32 == 0 {
					st17, a, c, ct = mq.encodeZeroAggBatch(w, st17, a, c, ct)
					continue
				}
				mSlice := mag32[mStripe0 : mStripe0+(w<<2)]
				xStart := 0
				if sFlag == 0 {
					for xStart < w {
						off := xStart << 2
						if (mSlice[off]|mSlice[off+1]|mSlice[off+2]|mSlice[off+3])&bitMask32 != 0 {
							break
						}
						xStart++
					}
					if xStart > 0 {
						st17, a, c, ct = mq.encodeZeroAggBatch(xStart, st17, a, c, ct)
					}
					if xStart == w {
						continue
					}
				}
				cL := uint32(0)
				cM := sCols[xStart+1]
				for x := xStart + 1; x <= w; x++ {
					cR := sCols[x+1]
					mCol := (x - 1) << 2
					if cM&colSigVisMask == 0 && (cL|cR)&colSigMask == 0 {
						mv0, mv1, mv2, mv3 := mSlice[mCol], mSlice[mCol+1], mSlice[mCol+2], mSlice[mCol+3]
						if (mv0|mv1|mv2|mv3)&bitMask32 == 0 {
							qe := uint32(st17 >> 48)
							na := a - qe
							if st17&1 == 0 && na >= 0x8000 {
								a = na
								c += qe
							} else {
								st17, a, c, ct = mq.encodeSlowStateReg(0, st17, na, c, ct)
							}
							cL, cM = cM, cR
							continue
						}
						mv := [4]uint32{mv0, mv1, mv2, mv3}
						run := 0
						if mv0&bitMask32 == 0 {
							run = 1
							if mv1&bitMask32 == 0 {
								run = 2
								if mv2&bitMask32 == 0 {
									run = 3
								}
							}
						}
						qe := uint32(st17 >> 48)
						na := a - qe
						if st17&1 == 1 && na >= 0x8000 {
							a = na
							c += qe
						} else {
							st17, a, c, ct = mq.encodeSlowStateReg(1, st17, na, c, ct)
						}
						a, c, ct = mq.encodeUniformMQReg(uint8(run>>1), a, c, ct)
						a, c, ct = mq.encodeUniformMQReg(uint8(run&1), a, c, ct)
						cM, a, c, ct = b.encodeSignColKnownFast32(cM, sBase+x, stripe+run, mv[run], reconF, 9, 0, mq, a, c, ct, needRates, &dBase)
						for r := run + 1; r < 4; r++ {
							ur := uint(r)
							north := (cM >> ur) & 1
							value := uint8((mv[r] >> shift) & 1)
							cx := int(vertCtx[north])
							st := mq.states[cx]
							qe := uint32(st >> 48)
							na := a - qe
							if value == uint8(st&1) && na >= 0x8000 {
								a = na
								c += qe
							} else {
								var nextSt uint64
								nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
								mq.states[cx] = nextSt
							}
							if value != 0 {
								signCx := 9
								var xorBit uint8
								if north != 0 {
									signCx = 10
									xorBit = uint8((cM >> (ur + 8)) & 1)
								}
								cM, a, c, ct = b.encodeSignColKnownFast32(cM, sBase+x, stripe+r, mv[r], reconF, signCx, xorBit, mq, a, c, ct, needRates, &dBase)
							}
						}
						sCols[x] = cM
						cL, cM = cM, cR
						continue
					}
					mask := (^(cM>>1 | cM>>16)) & 0xf
					origCM := cM
					cM &^= colVisMask
					if mask != 0 {
						nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
						for mask != 0 {
							r := bits.TrailingZeros32(mask)
							mask &= mask - 1
							ur := uint(r)
							mag := mSlice[mCol+r]
							value := uint8((mag >> shift) & 1)
							cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
							st := mq.states[cx]
							qe := uint32(st >> 48)
							na := a - qe
							if value == uint8(st&1) && na >= 0x8000 {
								a = na
								c += qe
							} else {
								var nextSt uint64
								nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
								mq.states[cx] = nextSt
							}
							if value != 0 {
								cM, a, c, ct = b.encodeSignColFast32(cL, cM, cR, sBase+x, stripe+r, mag, reconF, mq, a, c, ct, needRates, &dBase)
								if r < 3 {
									nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
								}
							}
						}
					}
					if cM != origCM {
						sCols[x] = cM
					}
					cL, cM = cM, cR
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
				continue
			}
			cL := uint32(0)
			cM := sCols[1]
			for x := 1; x <= w; x++ {
				cR := sCols[x+1]
				mCol := mStripe0 + ((x - 1) << 2)
				if cM&colSigVisMask == 0 && (cL|cR)&colSigMask == 0 {
					run := 0
					for run < 4 && b.magnitudeBit(mCol+run, plane) == 0 {
						run++
					}
					if run == 4 {
						qe := uint32(st17 >> 48)
						na := a - qe
						if st17&1 == 0 && na >= 0x8000 {
							a = na
							c += qe
						} else {
							st17, a, c, ct = mq.encodeSlowStateReg(0, st17, na, c, ct)
						}
						cL, cM = cM, cR
						continue
					}
					qe := uint32(st17 >> 48)
					na := a - qe
					if st17&1 == 1 && na >= 0x8000 {
						a = na
						c += qe
					} else {
						st17, a, c, ct = mq.encodeSlowStateReg(1, st17, na, c, ct)
					}
					a, c, ct = mq.encodeUniformMQReg(uint8(run>>1), a, c, ct)
					a, c, ct = mq.encodeUniformMQReg(uint8(run&1), a, c, ct)
					cM, a, c, ct = b.encodeSignCol(cL, cM, cR, sBase+x, stripe+run, mCol+run, plane, mq, a, c, ct, needRates, &dBase, &dROI)
					for r := run + 1; r < 4; r++ {
						ur := uint(r)
						north := (cM >> ur) & 1
						mi := mCol + r
						value := b.magnitudeBit(mi, plane)
						cx := int(vertCtx[north])
						st := mq.states[cx]
						qe := uint32(st >> 48)
						na := a - qe
						if value == uint8(st&1) && na >= 0x8000 {
							a = na
							c += qe
						} else {
							var nextSt uint64
							nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
							mq.states[cx] = nextSt
						}
						if value != 0 {
							cM, a, c, ct = b.encodeSignCol(cL, cM, cR, sBase+x, stripe+r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
						}
					}
					sCols[x] = cM
					cL, cM = cM, cR
					continue
				}
				mask := (^(cM>>1 | cM>>16)) & 0xf
				origCM := cM
				cM &^= colVisMask
				if mask != 0 {
					nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
					for mask != 0 {
						r := bits.TrailingZeros32(mask)
						mask &= mask - 1
						ur := uint(r)
						mi := mCol + r
						value := b.magnitudeBit(mi, plane)
						cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
						st := mq.states[cx]
						qe := uint32(st >> 48)
						na := a - qe
						if value == uint8(st&1) && na >= 0x8000 {
							a = na
							c += qe
						} else {
							var nextSt uint64
							nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
							mq.states[cx] = nextSt
						}
						if value != 0 {
							cM, a, c, ct = b.encodeSignCol(cL, cM, cR, sBase+x, stripe+r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
							if r < 3 {
								nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
							}
						}
					}
				}
				if cM != origCM {
					sCols[x] = cM
				}
				cL, cM = cM, cR
			}
			b.stripeState[sIdx&255] &^= stripeHasVisited
			continue
		}
		rowMask4 := uint32((1 << uint(rows)) - 1)
		cL := uint32(0)
		cM := sCols[1]
		for x := 1; x <= w; x++ {
			cR := sCols[x+1]
			mask := (^(cM>>1 | cM>>16)) & rowMask4
			origCM := cM
			cM &^= colVisMask
			if mask != 0 {
				nbr32 := t1NbrLeftLUT[cL&colSigMask] | t1NbrMidLUT[cM&colSigMask] | t1NbrRightLUT[cR&colSigMask]
				mCol := mStripe0 + ((x - 1) << 2)
				for mask != 0 {
					r := bits.TrailingZeros32(mask)
					mask &= mask - 1
					ur := uint(r)
					mi := mCol + r
					var value uint8
					if fast32 {
						value = uint8((mag32[mi] >> shift) & 1)
					} else {
						value = b.magnitudeBit(mi, plane)
					}
					cx := int(ctxTable[(nbr32>>((ur<<3)&31))&0xff]) & 15
					st := mq.states[cx]
					qe := uint32(st >> 48)
					na := a - qe
					if value == uint8(st&1) && na >= 0x8000 {
						a = na
						c += qe
					} else {
						var nextSt uint64
						nextSt, a, c, ct = mq.encodeSlowStateReg(value, st, na, c, ct)
						mq.states[cx] = nextSt
					}
					if value != 0 {
						if fast32 {
							cM, a, c, ct = b.encodeSignColFast32(cL, cM, cR, sBase+x, stripe+r, mag32[mi], reconF, mq, a, c, ct, needRates, &dBase)
						} else {
							cM, a, c, ct = b.encodeSignCol(cL, cM, cR, sBase+x, stripe+r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
						}
						if r+1 < rows {
							nbr32 |= uint32(t1NbrN) << (((ur + 1) << 3) & 31)
						}
					}
				}
			}
			if cM != origCM {
				sCols[x] = cM
			}
			cL, cM = cM, cR
		}
		b.stripeState[sIdx&255] &^= stripeHasVisited
	}
	mq.states[17] = st17
	if b.style&CodeBlockSegmentation != 0 {
		a, c, ct = mq.encodeUniformMQReg(1, a, c, ct)
		a, c, ct = mq.encodeUniformMQReg(0, a, c, ct)
		a, c, ct = mq.encodeUniformMQReg(1, a, c, ct)
		a, c, ct = mq.encodeUniformMQReg(0, a, c, ct)
	}
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	return dBase, dROI
}

// decodeSignColUniform32 在统一精度32位模式下通过8全寄存器参数与colSignLUT解码符号并仅更新单字跨条带边界
// 入参: mq MQ解码器, cM 本列状态, posInfo 打包的列位/纵坐标/幅度索引/位平面, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeSignColUniform32(mq *mqDecoder, cM uint32, posInfo uint64, a uint32, c uint64, ct, cLimit uint32) (uint32, uint32, uint64, uint32, uint32) {
	colPos := int(posInfo & 0xffff)
	y := int((posInfo >> 16) & 0xffff)
	mi := int((posInfo >> 32) & 0xffff)
	bitMask := uint32(1) << (uint(posInfo>>48) & 31)
	r := y & 3
	ur := uint(r) & 3
	cols := b.colStates
	s3 := cols[colPos-1 : colPos+2]
	cL, cR := s3[0], s3[2]
	vm := cM >> ur
	v4 := (vm & 5) | ((vm >> 7) & 10)
	h := (((cL >> 1) >> ur) & 0x101) | ((((cR >> 1) >> ur) & 0x101) << 1)
	h4 := (h | (h >> 6)) & 0xf
	entry := colSignLUT[h4|(v4<<4)]
	cx := int(entry & 15)
	st := mq.states[cx]
	qe := uint32(st >> 32)
	a -= qe
	var sym uint8
	if a > cLimit {
		sym = uint8(st & 1)
	} else if cLimit != ^uint32(0) {
		var shift uint32
		var nextIdx uint8
		if uint32(c>>32) >= a {
			c -= uint64(a) << 32
			if a < qe {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			} else {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			}
			a = qe
			shift = uint32(st>>24) & 15
		} else {
			if a < qe {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			} else {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			}
			shift = (2 - (a >> 30)) & 3
		}
		mq.states[cx] = mqPackedStates[nextIdx]
		shift &= 15
		a <<= shift
		if shift <= ct {
			c <<= shift
			ct -= shift
			cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
		} else {
			c, ct = mq.renormBytes(a, c, ct, shift)
			if mq.stdMode {
				cLimit = ^uint32(0)
			} else {
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			}
		}
	} else {
		var nextSt uint64
		sym, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
		mq.states[cx] = nextSt
	}
	negative := uint32(sym ^ (entry >> 4))
	cM |= (uint32(1) << (ur + 1)) | (negative << (ur + 9))
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	b.mag32[mi] = bitMask
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				cols[colPos-b.colStride] |= colDnSigBit | (negative << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			cols[colPos+b.colStride] |= colUpSigBit | (negative << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM, a, c, ct, cLimit
}

// decodeSignColKnownCtx 按已知符号上下文与预测位解码符号并更新列打包状态与跨条带边界
// 入参: cM 本列状态, sBase 条带列基址, x 1起始列索引, y 纵坐标, r 条带内行号, mi 幅度紧凑索引, plane 位平面, bitMask 位平面掩码, fastUniform 是否统一32位快路, cx 符号上下文, xorBit 符号预测位, mq MQ解码器, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeSignColKnownCtx(cM uint32, sBase, x, y, r, mi, plane int, bitMask uint32, fastUniform bool, cx int, xorBit uint8, mq *mqDecoder, a uint32, c uint64, ct, cLimit uint32) (uint32, uint32, uint64, uint32, uint32) {
	st := mq.states[cx]
	qe := uint32(st >> 32)
	a -= qe
	var sym uint8
	if a > cLimit {
		sym = uint8(st & 1)
	} else if cLimit != ^uint32(0) {
		var shift uint32
		var nextIdx uint8
		if uint32(c>>32) >= a {
			c -= uint64(a) << 32
			if a < qe {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			} else {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			}
			a = qe
			shift = uint32(st>>24) & 15
		} else {
			if a < qe {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			} else {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			}
			shift = (2 - (a >> 30)) & 3
		}
		mq.states[cx] = mqPackedStates[nextIdx]
		shift &= 15
		a <<= shift
		if shift <= ct {
			c <<= shift
			ct -= shift
			cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
		} else {
			c, ct = mq.renormBytes(a, c, ct, shift)
			if mq.stdMode {
				cLimit = ^uint32(0)
			} else {
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			}
		}
	} else {
		var nextSt uint64
		sym, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
		mq.states[cx] = nextSt
	}
	negative := uint32(sym ^ xorBit)
	ur := uint(r) & 3
	cM |= (uint32(1) << (ur + 1)) | (negative << (ur + 9))
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	if fastUniform {
		b.mag32[mi] = bitMask
	} else if b.roi == 0 && b.use32 && plane < int(b.precision) {
		b.mag32[mi] = bitMask
		b.lowest[mi] = uint8(plane)
	} else {
		if b.roi != 0 && plane >= int(b.roi) {
			b.setROI(mi)
		}
		b.decodeInitMagnitudeBit(mi, plane)
	}
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if r == 0 && sIdx > 0 && b.style&CodeBlockCausal == 0 {
		b.colStates[sBase-b.colStride+x] |= colDnSigBit | (negative << 13)
		b.stripeState[(sIdx-1)&255] |= stripeHasNbr
	} else if r == 3 && y+1 < b.height {
		b.colStates[sBase+b.colStride+x] |= colUpSigBit | (negative << 8)
		b.stripeState[(sIdx+1)&255] |= stripeHasNbr
	}
	return cM, a, c, ct, cLimit
}

// decodeSignCol 在通用精度或ROI模式下通过8全寄存器参数解码符号并更新列打包状态与幅度
// 入参: mq MQ解码器, cM 本列状态, posInfo 打包的列位/纵坐标/幅度索引/位平面, a 区间长度, c 码字寄存器, ct 剩余有效位数, cLimit 快速路径阈值
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余有效位数, uint32 快速路径阈值
func (b *codeBlock) decodeSignCol(mq *mqDecoder, cM uint32, posInfo uint64, a uint32, c uint64, ct, cLimit uint32) (uint32, uint32, uint64, uint32, uint32) {
	colPos := int(posInfo & 0xffff)
	y := int((posInfo >> 16) & 0xffff)
	mi := int((posInfo >> 32) & 0xffff)
	plane := int(posInfo >> 48)
	r := y & 3
	ur := uint(r) & 3
	cols := b.colStates
	s3 := cols[colPos-1 : colPos+2]
	cL, cR := s3[0], s3[2]
	vm := cM >> ur
	v4 := (vm & 5) | ((vm >> 7) & 10)
	h := (((cL >> 1) >> ur) & 0x101) | ((((cR >> 1) >> ur) & 0x101) << 1)
	h4 := (h | (h >> 6)) & 0xf
	entry := colSignLUT[h4|(v4<<4)]
	cx := int(entry & 15)
	st := mq.states[cx]
	qe := uint32(st >> 32)
	a -= qe
	var sym uint8
	if a > cLimit {
		sym = uint8(st & 1)
	} else if cLimit != ^uint32(0) {
		var shift uint32
		var nextIdx uint8
		if uint32(c>>32) >= a {
			c -= uint64(a) << 32
			if a < qe {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			} else {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			}
			a = qe
			shift = uint32(st>>24) & 15
		} else {
			if a < qe {
				sym = uint8(st&1) ^ 1
				nextIdx = uint8(st >> 16)
			} else {
				sym = uint8(st & 1)
				nextIdx = uint8(st >> 8)
			}
			shift = (2 - (a >> 30)) & 3
		}
		mq.states[cx] = mqPackedStates[nextIdx]
		shift &= 15
		a <<= shift
		if shift <= ct {
			c <<= shift
			ct -= shift
			cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
		} else {
			c, ct = mq.renormBytes(a, c, ct, shift)
			if mq.stdMode {
				cLimit = ^uint32(0)
			} else {
				cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
			}
		}
	} else {
		var nextSt uint64
		sym, nextSt, a, c, ct, cLimit = mq.decodeSlowStdReg(st, a, c, ct)
		mq.states[cx] = nextSt
	}
	negative := uint32(sym ^ (entry >> 4))
	cM |= (uint32(1) << (ur + 1)) | (negative << (ur + 9))
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	if b.roi == 0 && b.use32 && plane < int(b.precision) {
		b.mag32[mi] = uint32(1) << (uint(plane) & 31)
		b.lowest[mi] = uint8(plane)
	} else {
		if b.roi != 0 && plane >= int(b.roi) {
			b.setROI(mi)
		}
		b.decodeInitMagnitudeBit(mi, plane)
	}
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				cols[colPos-b.colStride] |= colDnSigBit | (negative << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			cols[colPos+b.colStride] |= colUpSigBit | (negative << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM, a, c, ct, cLimit
}

// decodeSignColRaw 在系数首次显著时从旁路位流解码符号并更新列打包状态与幅度
// 入参: cM 本列状态, sBase 条带列基址, x 1起始列索引, y 纵坐标, r 条带内行号, mi 幅度紧凑索引, plane 位平面, raw 旁路位流
// 返回: uint32 更新后的本列状态, error 错误信息
func (b *codeBlock) decodeSignColRaw(cM uint32, sBase, x, y, r, mi, plane int, raw *rawBits) (uint32, error) {
	negative, err := raw.bit()
	if err != nil {
		return cM, err
	}
	neg := uint32(negative)
	ur := uint(r)
	cM |= (uint32(1) << (ur + 1)) | (neg << (ur + 9))
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	if b.roi != 0 && plane >= int(b.roi) {
		b.setROI(mi)
	}
	b.decodeInitMagnitudeBit(mi, plane)
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if r == 0 && sIdx > 0 && b.style&CodeBlockCausal == 0 {
		b.colStates[sBase-b.colStride+x] |= colDnSigBit | (neg << 13)
		b.stripeState[(sIdx-1)&255] |= stripeHasNbr
	} else if r == 3 && y+1 < b.height {
		b.colStates[sBase+b.colStride+x] |= colUpSigBit | (neg << 8)
		b.stripeState[(sIdx+1)&255] |= stripeHasNbr
	}
	return cM, nil
}

// encodeSignColFast32 在无ROI 32位系数首次显著时通过32位列打包状态与colSignLUT编码符号并仅更新跨条带单字边界
// 入参: cL 左列状态, cM 本列状态, cR 右列状态, colPos 本列在colStates中的下标, y 纵坐标, mag 32位幅度值, reconF 当前位平面重建值, mq MQ编码器, a 区间长度, c 码寄存器, ct 剩余有效位数, needRates 是否累计失真, dBase 非ROI失真累计地址
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint32 码寄存器, uint32 剩余有效位数
func (b *codeBlock) encodeSignColFast32(cL, cM, cR uint32, colPos, y int, mag uint32, reconF float64, mq *mqEncoder, a, c, ct uint32, needRates bool, dBase *float64) (uint32, uint32, uint32, uint32) {
	r := y & 3
	ur := uint(r) & 3
	negative := uint8((cM >> (ur + 9)) & 1)
	vm := cM >> ur
	v4 := (vm & 5) | ((vm >> 7) & 10)
	h := (((cL >> 1) >> ur) & 0x101) | ((((cR >> 1) >> ur) & 0x101) << 1)
	h4 := (h | (h >> 6)) & 0xf
	entry := colSignLUT[h4|(v4<<4)]
	cx := int(entry & 15)
	sym := negative ^ (entry >> 4)
	st := mq.states[cx]
	qe := uint32(st >> 48)
	na := a - qe
	if sym == uint8(st&1) && na >= 0x8000 {
		a = na
		c += qe
	} else {
		var nextSt uint64
		nextSt, a, c, ct = mq.encodeSlowStateReg(sym, st, na, c, ct)
		mq.states[cx] = nextSt
	}
	cM |= uint32(1) << (ur + 1)
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	if needRates {
		oldErr := float64(mag)
		newErr := oldErr - reconF
		*dBase += (newErr - oldErr) * (newErr + oldErr)
	}
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				b.colStates[colPos-b.colStride] |= colDnSigBit | (uint32(negative) << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			b.colStates[colPos+b.colStride] |= colUpSigBit | (uint32(negative) << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM, a, c, ct
}

// encodeSignColKnownFast32 按已知符号上下文与预测位编码无ROI 32位系数符号并更新列打包状态
// 入参: cM 本列状态, colPos 本列在colStates中的下标, y 纵坐标, mag 32位幅度值, reconF 当前位平面重建值, cx 符号上下文, xorBit 预测位, mq MQ编码器, a 区间长度, c 码寄存器, ct 剩余有效位数, needRates 是否累计失真, dBase 非ROI失真累计地址
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint32 码寄存器, uint32 剩余有效位数
func (b *codeBlock) encodeSignColKnownFast32(cM uint32, colPos, y int, mag uint32, reconF float64, cx int, xorBit uint8, mq *mqEncoder, a, c, ct uint32, needRates bool, dBase *float64) (uint32, uint32, uint32, uint32) {
	r := y & 3
	ur := uint(r) & 3
	negative := uint8((cM >> (ur + 9)) & 1)
	sym := negative ^ xorBit
	st := mq.states[cx]
	qe := uint32(st >> 48)
	na := a - qe
	if sym == uint8(st&1) && na >= 0x8000 {
		a = na
		c += qe
	} else {
		var nextSt uint64
		nextSt, a, c, ct = mq.encodeSlowStateReg(sym, st, na, c, ct)
		mq.states[cx] = nextSt
	}
	cM |= uint32(1) << (ur + 1)
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	if needRates {
		oldErr := float64(mag)
		newErr := oldErr - reconF
		*dBase += (newErr - oldErr) * (newErr + oldErr)
	}
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				b.colStates[colPos-b.colStride] |= colDnSigBit | (uint32(negative) << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			b.colStates[colPos+b.colStride] |= colUpSigBit | (uint32(negative) << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM, a, c, ct
}

// encodeSignCol 在通用精度或ROI模式下通过32位列打包状态编码符号并按需累计失真变化量
// 入参: cL 左列状态, cM 本列状态, cR 右列状态, colPos 本列在colStates中的下标, y 纵坐标, mi 条带列优先幅度索引, plane 位平面, mq MQ编码器, a 区间长度, c 码寄存器, ct 剩余有效位数, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
// 返回: uint32 更新后的本列状态, uint32 区间长度, uint32 码寄存器, uint32 剩余有效位数
func (b *codeBlock) encodeSignCol(cL, cM, cR uint32, colPos, y, mi, plane int, mq *mqEncoder, a, c, ct uint32, needRates bool, dBase, dROI *float64) (uint32, uint32, uint32, uint32) {
	r := y & 3
	ur := uint(r) & 3
	negative := uint8((cM >> (ur + 9)) & 1)
	vm := cM >> ur
	v4 := (vm & 5) | ((vm >> 7) & 10)
	h := (((cL >> 1) >> ur) & 0x101) | ((((cR >> 1) >> ur) & 0x101) << 1)
	h4 := (h | (h >> 6)) & 0xf
	entry := colSignLUT[h4|(v4<<4)]
	cx := int(entry & 15)
	sym := negative ^ (entry >> 4)
	st := mq.states[cx]
	qe := uint32(st >> 48)
	na := a - qe
	if sym == uint8(st&1) && na >= 0x8000 {
		a = na
		c += qe
	} else {
		var nextSt uint64
		nextSt, a, c, ct = mq.encodeSlowStateReg(sym, st, na, c, ct)
		mq.states[cx] = nextSt
	}
	cM |= uint32(1) << (ur + 1)
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	if needRates {
		b.addSignDelta(mi, plane, dBase, dROI)
	}
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				b.colStates[colPos-b.colStride] |= colDnSigBit | (uint32(negative) << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			b.colStates[colPos+b.colStride] |= colUpSigBit | (uint32(negative) << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM, a, c, ct
}

// encodeSignColRaw 在系数首次显著时向旁路位流编码符号并更新列打包状态与跨条带边界
// 入参: cM 本列状态, colPos 本列在colStates中的下标, y 纵坐标, mi 条带列优先幅度索引, plane 位平面, writer 旁路位流写入器, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
// 返回: uint32 更新后的本列状态
func (b *codeBlock) encodeSignColRaw(cM uint32, colPos, y, mi, plane int, writer *packetWriter, needRates bool, dBase, dROI *float64) uint32 {
	r := y & 3
	ur := uint(r) & 3
	negative := uint8((cM >> (ur + 9)) & 1)
	writer.bit(negative)
	cM |= uint32(1) << (ur + 1)
	if !b.hasSig {
		b.hasSig = true
		b.colDirtyStripes = (b.height + 3) >> 2
	}
	if needRates {
		b.addSignDelta(mi, plane, dBase, dROI)
	}
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	if (r+1)&2 == 0 {
		if r == 0 {
			if sIdx > 0 && b.style&CodeBlockCausal == 0 {
				b.colStates[colPos-b.colStride] |= colDnSigBit | (uint32(negative) << 13)
				b.stripeState[(sIdx-1)&255] |= stripeHasNbr
			}
		} else if y+1 < b.height {
			b.colStates[colPos+b.colStride] |= colUpSigBit | (uint32(negative) << 8)
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return cM
}

// magnitudeValue 按当前缓冲位宽读取系数幅度
// 入参: index 系数紧凑索引
// 返回: uint64 系数幅度
func (b *codeBlock) magnitudeValue(index int) uint64 {
	if b.use32 {
		return uint64(b.mag32[index])
	}
	return b.magnitude[index]
}

// addSignDelta 累加样本首次显著带来的重建失真变化量
// 入参: index 系数紧凑索引, plane 码流位平面, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) addSignDelta(index, plane int, dBase, dROI *float64) {
	isROI := b.roi != 0 && b.isROI(index)
	eff := plane
	if isROI {
		eff -= int(b.roi)
	}
	m := b.magnitudeValue(index)
	recon := uint64(1)
	if eff > 0 {
		recon = (uint64(1) << eff) | (uint64(1) << (eff - 1))
	}
	oldErr := float64(m)
	newErr := float64(m) - float64(recon)
	delta := (newErr - oldErr) * (newErr + oldErr)
	if isROI {
		*dROI += delta
		return
	}
	*dBase += delta
}

// addRefineDelta 累加样本幅度细化带来的重建失真变化量
// 入参: index 系数紧凑索引, plane 码流位平面, value 细化位值, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) addRefineDelta(index, plane int, value uint8, dBase, dROI *float64) {
	isROI := b.roi != 0 && b.isROI(index)
	eff := plane
	if isROI {
		eff -= int(b.roi)
	}
	if eff < 0 {
		return
	}
	r := b.magnitudeValue(index) & ((uint64(1) << eff) - 1)
	eOld := float64(r)
	if value == 0 {
		eOld -= float64(uint64(1) << eff)
	}
	var eNew float64
	if eff > 0 {
		eNew = float64(r) - float64(uint64(1)<<(eff-1))
	}
	delta := (eNew - eOld) * (eNew + eOld)
	if isROI {
		*dROI += delta
		return
	}
	*dBase += delta
}

// magnitudeBit 读取系数对应的码流位平面，ROI低位保持为零
// 入参: index 系数紧凑索引, plane 码流位平面
// 返回: uint8 位值
func (b *codeBlock) magnitudeBit(index, plane int) uint8 {
	if b.roi != 0 && b.isROI(index) {
		plane -= int(b.roi)
	}
	if plane < 0 {
		return 0
	}
	if b.use32 {
		return uint8(b.mag32[index] >> plane & 1)
	}
	return uint8(b.magnitude[index] >> plane & 1)
}

// decodeInitMagnitudeBit 在系数首次显著时初始化幅度与已解码精度
// 入参: index 系数紧凑索引, plane 码流位平面
func (b *codeBlock) decodeInitMagnitudeBit(index, plane int) {
	if b.roi != 0 && b.isROI(index) {
		plane -= int(b.roi)
	}
	if plane >= int(b.precision) {
		if b.use32 {
			b.mag32[index] = 0
		} else {
			b.magnitude[index] = 0
		}
		if !b.uniformLow {
			b.lowest[index] = b.precision
		}
		return
	}
	if b.use32 {
		if plane >= 0 {
			b.mag32[index] = uint32(1) << plane
		} else {
			b.mag32[index] = 0
		}
	} else {
		if plane >= 0 {
			b.magnitude[index] = uint64(1) << plane
		} else {
			b.magnitude[index] = 0
		}
	}
	if !b.uniformLow {
		b.lowest[index] = uint8(max(0, plane))
	}
}

// decodeStoreMagnitudeBit 根据ROI移位量还原系数位，更新幅度和已解码精度
// 入参: index 系数紧凑索引, plane 码流位平面, value 位值
func (b *codeBlock) decodeStoreMagnitudeBit(index, plane int, value uint8) {
	if b.roi != 0 && b.isROI(index) {
		plane -= int(b.roi)
	}
	if plane >= int(b.precision) {
		if !b.uniformLow {
			b.lowest[index] = b.precision
		}
		return
	}
	if plane >= 0 {
		if b.use32 {
			b.mag32[index] |= uint32(value) << plane
		} else {
			b.magnitude[index] |= uint64(value) << plane
		}
	}
	if !b.uniformLow {
		b.lowest[index] = uint8(max(0, plane))
	}
}

// coefficient 返回有符号系数，可使用未解码区间的中点重建
// 入参: index 系数行优先索引, midpoint 是否使用中点
// 返回: int64 系数
func (b *codeBlock) coefficient(index int, midpoint bool) int64 {
	y, x := index/b.width, index%b.width
	col := b.colStates[(y>>2)*b.colStride+x+1]
	ur := uint(y & 3)
	if col&(uint32(1)<<(ur+1)) == 0 {
		return 0
	}
	neg := col&(uint32(1)<<(ur+9)) != 0
	mi := (y>>2)*(b.width<<2) + (x << 2) + (y & 3)
	var v uint64
	if b.use32 {
		v = uint64(b.mag32[mi])
	} else {
		v = b.magnitude[mi]
	}
	if v == 0 {
		return 0
	}
	if midpoint {
		low := b.commonLow
		if !b.uniformLow {
			low = b.lowest[mi]
		}
		if low > 0 {
			v |= uint64(1) << (low - 1)
		}
	}
	if neg {
		return -int64(v)
	}
	return int64(v)
}
