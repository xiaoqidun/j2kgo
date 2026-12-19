// Copyright 2026 肖其顿 (XIAO QI DUN)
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

// t1MaxStateElems 含左右1列哨兵的最大合法码块条带列优先状态字数量，对应4×1024码块形状
const t1MaxStateElems = 256 * (4 + 2) * 4

// 单uint16码块状态字位布局，合并8邻域显著掩码、正交邻域符号与样本状态
const (
	t1NbrW    uint16 = 1 << 0
	t1NbrE    uint16 = 1 << 1
	t1NbrN    uint16 = 1 << 2
	t1NbrS    uint16 = 1 << 3
	t1NbrNW   uint16 = 1 << 4
	t1NbrNE   uint16 = 1 << 5
	t1NbrSW   uint16 = 1 << 6
	t1NbrSE   uint16 = 1 << 7
	t1NbrMask uint16 = 0xff
	t1NegW    uint16 = 1 << 8
	t1NegE    uint16 = 1 << 9
	t1NegN    uint16 = 1 << 10
	t1NegS    uint16 = 1 << 11
	t1Sig     uint16 = 1 << 12
	t1Neg     uint16 = 1 << 13
	t1Visited uint16 = 1 << 14
	t1Refined uint16 = 1 << 15
)

// 4行条带级聚合标志，用于整条全零与全显著快跳
const (
	stripeHasNbr uint8 = 1 << iota
	stripeHasSig
	stripeHasVisited
)

// blockContexts 保存各子带方向和邻接显著状态对应的上下文索引
var blockContexts = makeBlockContexts()

// signLUT 将4正交邻域显著与负号8位掩码直接映射为符号上下文及预测位
var signLUT = makeSignLUT()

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

// codeBlock 保存系数幅度、条带列优先紧凑状态表及逐遍编解码状态
type codeBlock struct {
	width, height int
	stripeStride  int
	orientation   bandOrientation
	style         CodeBlockStyle
	roi           uint8
	precision     uint8
	use32         bool
	hasSig        bool
	uniformLow    bool
	commonLow     uint8
	roiDirty      bool
	mag32         []uint32
	magnitude     []uint64
	states        []uint16
	lowest          []uint8
	rowSig          [16]uint64
	stripeState     [256]uint8
	stripeUnsig     [256]uint16
	stripeOr32      [256]uint32
	stripeOr32Valid bool
	roiBits         [64]uint64
}

// reuseCodeBlock 校验码块参数，按位宽选择幅度缓冲并清空条带列优先紧凑状态表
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
	stripeStride := (width + 2) * 4
	stripes := (height + 3) >> 2
	stateN := stripes * stripeStride
	if buffer == nil || cap(buffer.mag32) < n || cap(buffer.lowest) < n || cap(buffer.states) < stateN {
		buffer = newBlockBufferSized(n, stateN)
	}
	states := buffer.states[:stateN]
	clear(states)
	rowWords := (height + 63) >> 6
	clear(buffer.rowSig[:rowWords])
	clear(buffer.stripeState[:stripes])
	buffer.stripeOr32Valid = false
	for sIdx := range stripes {
		rows := min(4, height-sIdx*4)
		buffer.stripeUnsig[sIdx] = uint16(rows * width)
	}
	if buffer.roiDirty {
		clear(buffer.roiBits[:])
		buffer.roiDirty = false
	}
	lowest := buffer.lowest[:n]
	mag32 := buffer.mag32[:n]
	mag64 := buffer.magnitude
	if !use32 {
		if cap(mag64) < n {
			mag64 = make([]uint64, n)
		} else {
			mag64 = mag64[:n]
		}
	}
	buffer.width = width
	buffer.height = height
	buffer.stripeStride = stripeStride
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
	buffer.states = states
	buffer.lowest = lowest
	return buffer, nil
}

// newBlockBuffer 分配可复用标准码块工作缓冲，条带状态表按最大合法形状预分配
// 入参: samples 最大码块样本数
// 返回: *codeBlock 空白工作缓冲
func newBlockBuffer(samples int) *codeBlock {
	return newBlockBufferSized(samples, t1MaxStateElems)
}

// newBlockBufferSized 按指定样本数与状态字数量分配码块工作缓冲
// 入参: samples 样本容量, stateN 状态字容量
// 返回: *codeBlock 空白工作缓冲
func newBlockBufferSized(samples, stateN int) *codeBlock {
	return &codeBlock{
		mag32:  make([]uint32, samples),
		states: make([]uint16, stateN),
		lowest: make([]uint8, samples),
	}
}

// stateIndex 返回样本坐标在条带列优先紧凑状态表中的下标
// 入参: x 横坐标, y 纵坐标
// 返回: int 状态字下标
func (b *codeBlock) stateIndex(x, y int) int {
	return (y>>2)*b.stripeStride + (x+1)*4 + (y & 3)
}

// isROI 查询指定样本紧凑索引是否属于ROI区域
// 入参: index 样本紧凑索引
// 返回: bool 是否为ROI样本
func (b *codeBlock) isROI(index int) bool {
	return b.roiBits[index>>6]&(uint64(1)<<(uint(index)&63)) != 0
}

// setROI 标记指定样本紧凑索引属于ROI区域
// 入参: index 样本紧凑索引
func (b *codeBlock) setROI(index int) {
	b.roiBits[index>>6] |= uint64(1) << (uint(index) & 63)
	b.roiDirty = true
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
	if err := ctx.Err(); err != nil {
		return encodedBlock{}, nil, err
	}
	result := encodedBlock{bitPlanes: planes}
	if planes == 0 {
		if needRates {
			return result, []ratePoint{{}}, nil
		}
		return result, nil, nil
	}
	total := 3*planes - 2
	var points []ratePoint
	var shiftBuf [876]int
	distBase, distROI := initBase, initROI
	roiShift2 := 2 * int(b.roi)
	if needRates {
		points = make([]ratePoint, total+1)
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
				mq.states = initialMQStates()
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
		var out []byte
		if len(data) > 0 {
			out = make([]byte, len(data))
			copy(out, data)
		}
		if scratch != nil {
			scratch.mqBuf = mq.data[:0]
		}
		result.segments = []blockSegment{{data: out, passes: total}}
		return result, points, nil
	}
	var segLens [876]int
	var segPasses [876]int
	segCount := 0
	var staged []byte
	if scratch != nil {
		staged = scratch.codewordBuf[:0]
	}
	byteOffset := 0
	states := initialMQStates()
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
					states = initialMQStates()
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
					mq.states = initialMQStates()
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
	return result, points, nil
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

// makeSignLUT 预计算T.800表D.2和D.3的256项单次查表，低4位为上下文索引，第4位为符号预测位
// 返回: [256]uint8 符号上下文查找表
func makeSignLUT() [256]uint8 {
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
		hc := contrib(idx&1, (idx>>4)&1) + contrib((idx>>1)&1, (idx>>5)&1)
		vc := contrib((idx>>2)&1, (idx>>6)&1) + contrib((idx>>3)&1, (idx>>7)&1)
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

// decode 逐遍解码码块，按编码段分离标准MQ路径与旁路路径并判定统一最低有效位平面快路
// 入参: encoded 码块数据
// 返回: error 错误信息
func (b *codeBlock) decode(encoded encodedBlock) error {
	total, first := max(0, 3*encoded.bitPlanes-2), 0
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
	states := initialMQStates()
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
					states = initialMQStates()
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
		mq.states = states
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
				mq.states = initialMQStates()
			}
		}
		states = mq.states
		first += segment.passes
	}
	return nil
}

// decodeSPPMQ 执行标准MQ解码端显著性传播遍，单BCE逆序预检、顺序行预取与CMOV无分支转移消除冗余开销
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSPPMQ(plane int, mq *mqDecoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return
	}
	states := b.states
	ctxTable := &blockContexts[b.orientation&3]
	a, c, ct := mq.a, mq.c, mq.ct
	fastUniform := b.uniformLow && b.use32
	bitMask := uint32(1) << (uint(plane) & 31)
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x := range w {
			off := x << 2
			c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
			if (c0|c1|c2|c3)&t1NbrMask == 0 || (rows == 4 && (c0&c1&c2&c3)&t1Sig != 0) {
				continue
			}
			colOff := sBase + off
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+(r&3)]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				sSlice[off+(r&3)] = st | t1Visited
				cx := int(ctxTable[st&t1NbrMask]) & 15
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				var bit uint8
				if c >= t.qe48 {
					c -= t.qe48
					if na >= 0x8000 {
						a = na
						bit = mst & 1
					} else {
						bit = mst & 1
						nextSt := t.nmps
						if na < t.qe {
							bit ^= 1
							nextSt = t.nlps
						}
						mq.states[cx] = nextSt
						n := (2 - (na >> 14)) & 3
						if n <= ct {
							a = na << n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormSlowReg(na, c, ct, n)
						}
					}
				} else {
					bit = (mst & 1) ^ 1
					nextSt := t.nlps
					if na < t.qe {
						bit = mst & 1
						nextSt = t.nmps
					}
					mq.states[cx] = nextSt
					n := uint32(t.qeShift) & 15
					if n <= ct {
						a = t.qe << n
						c <<= n
						ct -= n
					} else {
						a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
					}
				}
				if bit != 0 {
					if fastUniform {
						a, c, ct = b.decodeSignMQRegUniform32(stripe+r, colOff, r, mi, bitMask, mq, a, c, ct)
					} else {
						a, c, ct = b.decodeSignMQReg(x, stripe+r, colOff, r, plane, mq, a, c, ct)
					}
				}
			}
		}
	}
	mq.a, mq.c, mq.ct = a, c, ct
}

// decodeSPPRaw 执行旁路解码端显著性传播遍
// 入参: plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeSPPRaw(plane int, raw *rawBits) error {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		rows := min(4, h-stripe)
		for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
			if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1NbrMask == 0 {
				continue
			}
			colOff := sBase + off
			for r := range rows {
				st := sSlice[off+r]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				sSlice[off+r] = st | t1Visited
				bit, err := raw.bit()
				if err != nil {
					return err
				}
				if bit != 0 {
					if err := b.decodeSignRaw(x, stripe+r, colOff, r, plane, raw); err != nil {
						return err
					}
				}
			}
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

// decodeMRPMQUniform32 在统一最低精度32位模式下通过单核CMOV无分支MQ、st16寄存器缓存与顺序行预取执行幅度细化遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQUniform32(plane int, mq *mqDecoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return
	}
	states := b.states
	mag32 := b.mag32
	bitMask := uint32(1) << (uint(plane) & 31)
	a, c, ct := mq.a, mq.c, mq.ct
	st16 := mq.states[16]
	t16 := &mqTransitions[st16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		mSlice := mag32[mRow0 : mRow0+rows*w]
		for x := range w {
			off := x << 2
			c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
			if ((c0&^(c0>>2))|(c1&^(c1>>2))|(c2&^(c2>>2))|(c3&^(c3>>2)))&t1Sig == 0 {
				continue
			}
			for r, mi := 0, x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+(r&3)]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				var cx int
				var mst uint8
				var t *mqTransition
				if st&t1Refined != 0 {
					cx = 16
					mst = st16
					t = t16
				} else {
					cx = (14 + int((uint32(st&t1NbrMask)+255)>>8)) & 15
					mst = mq.states[cx]
					t = &mqTransitions[mst]
					sSlice[off+(r&3)] = st | t1Refined
				}
				na := a - t.qe
				var bit uint8
				if c >= t.qe48 {
					c -= t.qe48
					if na >= 0x8000 {
						a = na
						bit = mst & 1
					} else {
						bit = mst & 1
						nextSt := t.nmps
						if na < t.qe {
							bit ^= 1
							nextSt = t.nlps
						}
						if cx == 16 {
							st16 = nextSt
							t16 = &mqTransitions[st16]
						} else {
							mq.states[cx&15] = nextSt
						}
						n := (2 - (na >> 14)) & 3
						if n <= ct {
							a = na << n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormSlowReg(na, c, ct, n)
						}
					}
				} else {
					bit = (mst & 1) ^ 1
					nextSt := t.nlps
					if na < t.qe {
						bit = mst & 1
						nextSt = t.nmps
					}
					qe := t.qe
					n := uint32(t.qeShift) & 15
					if cx == 16 {
						st16 = nextSt
						t16 = &mqTransitions[st16]
					} else {
						mq.states[cx&15] = nextSt
					}
					if n <= ct {
						a = qe << n
						c <<= n
						ct -= n
					} else {
						a, c, ct = mq.renormSlowReg(qe, c, ct, n)
					}
				}
				if bit != 0 {
					mSlice[mi] |= bitMask
				}
			}
		}
	}
	mq.a, mq.c, mq.ct = a, c, ct
	mq.states[16] = st16
}

// decodeMRPMQFast32 在无ROI非统一精度32位模式下执行MQ幅度细化遍并维护样本最低位平面
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQFast32(plane int, mq *mqDecoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	mag32, lowest := b.mag32, b.lowest
	bitMask := uint32(1) << (uint(plane) & 31)
	low := uint8(plane)
	a, c, ct := mq.a, mq.c, mq.ct
	st16 := mq.states[16]
	t16 := &mqTransitions[st16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		mSlice := mag32[mRow0 : mRow0+rows*w]
		lSlice := lowest[mRow0 : mRow0+rows*w]
		for x, off := 0, 0; x < w; x, off = x+1, off+4 {
			c3 := sSlice[off+3]
			c0, c1, c2 := sSlice[off], sSlice[off+1], sSlice[off+2]
			if ((c0&^(c0>>2))|(c1&^(c1>>2))|(c2&^(c2>>2))|(c3&^(c3>>2)))&t1Sig == 0 {
				continue
			}
			for r, mi := 0, x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+(r&3)]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				var cx int
				var mst uint8
				var t *mqTransition
				if st&t1Refined != 0 {
					cx = 16
					mst = st16
					t = t16
				} else {
					cx = 14 + int((uint32(st&t1NbrMask)+255)>>8)
					mst = mq.states[cx]
					t = &mqTransitions[mst]
					sSlice[off+(r&3)] = st | t1Refined
				}
				na := a - t.qe
				var bit uint8
				if na >= 0x8000 && c >= t.qe48 {
					a = na
					c -= t.qe48
					bit = mst & 1
				} else {
					var nextSt uint8
					bit, nextSt, a, c, ct = mq.decodeSlowStateReg(mst, t, na, c, ct)
					if cx == 16 {
						st16 = nextSt
						t16 = &mqTransitions[st16]
					} else {
						mq.states[cx] = nextSt
					}
				}
				if bit != 0 {
					mSlice[mi] |= bitMask
				}
				lSlice[mi] = low
			}
		}
	}
	mq.a, mq.c, mq.ct = a, c, ct
	mq.states[16] = st16
}

// decodeMRPMQSlow 处理64位幅度或ROI模式下的MQ幅度细化遍
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQSlow(plane int, mq *mqDecoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	a, c, ct := mq.a, mq.c, mq.ct
	st14, st15, st16 := mq.states[14], mq.states[15], mq.states[16]
	t14, t15, t16 := &mqTransitions[st14], &mqTransitions[st15], &mqTransitions[st16]
	if b.roi == 0 && !b.use32 && plane < int(b.precision) {
		mag64, lowest := b.magnitude, b.lowest
		bitMask := uint64(1) << (uint(plane) & 63)
		low := uint8(plane)
		writeLow := !b.uniformLow
		for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
			if b.stripeState[sIdx&255]&stripeHasSig == 0 {
				continue
			}
			sBase := sIdx*stride + 4
			sSlice := states[sBase : sBase+w*4]
			mRow0 := stripe * w
			rows := min(4, h-stripe)
			for off := 0; off+3 < len(sSlice); off += 4 {
				if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1Sig == 0 {
					continue
				}
				for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
					st := sSlice[off+r]
					if st&(t1Sig|t1Visited) != t1Sig {
						continue
					}
					var bit uint8
					if st&t1Refined != 0 {
						na := a - t16.qe
						if na >= 0x8000 && c >= t16.qe48 {
							a = na
							c -= t16.qe48
							bit = st16 & 1
						} else {
							bit, st16, a, c, ct = mq.decodeSlowStateReg(st16, t16, na, c, ct)
							t16 = &mqTransitions[st16]
						}
					} else if st&t1NbrMask != 0 {
						na := a - t15.qe
						if na >= 0x8000 && c >= t15.qe48 {
							a = na
							c -= t15.qe48
							bit = st15 & 1
						} else {
							bit, st15, a, c, ct = mq.decodeSlowStateReg(st15, t15, na, c, ct)
							t15 = &mqTransitions[st15]
						}
						sSlice[off+r] = st | t1Refined
					} else {
						na := a - t14.qe
						if na >= 0x8000 && c >= t14.qe48 {
							a = na
							c -= t14.qe48
							bit = st14 & 1
						} else {
							bit, st14, a, c, ct = mq.decodeSlowStateReg(st14, t14, na, c, ct)
							t14 = &mqTransitions[st14]
						}
						sSlice[off+r] = st | t1Refined
					}
					if bit != 0 {
						mag64[mi] |= bitMask
					}
					if writeLow {
						lowest[mi] = low
					}
				}
			}
		}
		mq.a, mq.c, mq.ct = a, c, ct
		mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
		return
	}
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for off := 0; off+3 < len(sSlice); off += 4 {
			if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				var bit uint8
				if st&t1Refined != 0 {
					na := a - t16.qe
					if na >= 0x8000 && c >= t16.qe48 {
						a = na
						c -= t16.qe48
						bit = st16 & 1
					} else {
						bit, st16, a, c, ct = mq.decodeSlowStateReg(st16, t16, na, c, ct)
						t16 = &mqTransitions[st16]
					}
				} else if st&t1NbrMask != 0 {
					na := a - t15.qe
					if na >= 0x8000 && c >= t15.qe48 {
						a = na
						c -= t15.qe48
						bit = st15 & 1
					} else {
						bit, st15, a, c, ct = mq.decodeSlowStateReg(st15, t15, na, c, ct)
						t15 = &mqTransitions[st15]
					}
					sSlice[off+r] = st | t1Refined
				} else {
					na := a - t14.qe
					if na >= 0x8000 && c >= t14.qe48 {
						a = na
						c -= t14.qe48
						bit = st14 & 1
					} else {
						bit, st14, a, c, ct = mq.decodeSlowStateReg(st14, t14, na, c, ct)
						t14 = &mqTransitions[st14]
					}
					sSlice[off+r] = st | t1Refined
				}
				b.decodeStoreMagnitudeBit(mi, plane, bit)
			}
		}
	}
	mq.a, mq.c, mq.ct = a, c, ct
	mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
}

// decodeMRPRaw 执行旁路解码端幅度细化遍，外提无ROI快速路径并跳过全零条带
// 入参: plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeMRPRaw(plane int, raw *rawBits) error {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	if b.roi == 0 && b.use32 && plane < int(b.precision) {
		mag32, lowest := b.mag32, b.lowest
		bit := uint32(1) << (uint(plane) & 31)
		low := uint8(plane)
		writeLow := !b.uniformLow
		for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
			if b.stripeState[sIdx&255]&stripeHasSig == 0 {
				continue
			}
			sBase := sIdx*stride + 4
			sSlice := states[sBase : sBase+w*4]
			mRow0 := stripe * w
			rows := min(4, h-stripe)
			for off := 0; off+3 < len(sSlice); off += 4 {
				if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1Sig == 0 {
					continue
				}
				for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
					st := sSlice[off+r]
					if st&(t1Sig|t1Visited) != t1Sig {
						continue
					}
					value, err := raw.bit()
					if err != nil {
						return err
					}
					if value != 0 {
						mag32[mi] |= bit
					}
					if writeLow {
						lowest[mi] = low
					}
					if st&t1Refined == 0 {
						sSlice[off+r] = st | t1Refined
					}
				}
			}
		}
		return nil
	}
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for off := 0; off+3 < len(sSlice); off += 4 {
			if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				value, err := raw.bit()
				if err != nil {
					return err
				}
				b.decodeStoreMagnitudeBit(mi, plane, value)
				if st&t1Refined == 0 {
					sSlice[off+r] = st | t1Refined
				}
			}
		}
	}
	return nil
}

// decodeCUPMQ 执行解码端清理遍，支持全显著条带快跳、全零条带批量跳过、零BCE列访问与无分支移位
// 入参: plane 位平面, mq MQ解码器
// 返回: error 错误信息
func (b *codeBlock) decodeCUPMQ(plane int, mq *mqDecoder) error {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return nil
	}
	states := b.states
	ctxTable := &blockContexts[b.orientation&3]
	a, c, ct := mq.a, mq.c, mq.ct
	st17 := mq.states[17]
	t17 := &mqTransitions[st17]
	fastUniform := b.uniformLow && b.use32
	bitMask := uint32(1) << (uint(plane) & 31)
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		sFlag := b.stripeState[sIdx&255]
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		if b.stripeUnsig[sIdx&255] == 0 {
			if sFlag&stripeHasVisited != 0 {
				for i := range sSlice {
					sSlice[i] &^= t1Visited
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
			}
			continue
		}
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		if rows == 4 {
			xStart := 0
			if sFlag == 0 {
				for xStart < w {
					qe := t17.qe
					if st17&1 == 0 && qe < 0x1000 {
						limit := min(a-0x8000, uint32(c>>48))
						if limit >= qe {
							step := min(w-xStart, int(limit/qe))
							delta := uint32(step) * qe
							a -= delta
							c -= uint64(delta) << 48
							xStart += step
							continue
						}
					}
					na := a - qe
					var agg uint8
					if na >= 0x8000 && c >= t17.qe48 {
						a = na
						c -= t17.qe48
						agg = st17 & 1
					} else {
						agg, st17, a, c, ct = mq.decodeSlowStateReg(st17, t17, na, c, ct)
						t17 = &mqTransitions[st17]
					}
					if agg != 0 {
						break
					}
					xStart++
				}
				if xStart == w {
					continue
				}
				if ct < 4 {
					c, ct = mq.refillReg(c, ct, 4)
				}
				var hi, lo uint8
				hi, a, c, ct = decodeUniformMQReg(a, c, ct)
				lo, a, c, ct = decodeUniformMQReg(a, c, ct)
				run := int(hi<<1 | lo)
				off := xStart * 4
				colOff := sBase + off
				if fastUniform {
					a, c, ct = b.decodeSignMQRegUniform32(stripe+run, colOff, run, mRow0+run*w+xStart, bitMask, mq, a, c, ct)
				} else {
					a, c, ct = b.decodeSignMQReg(xStart, stripe+run, colOff, run, plane, mq, a, c, ct)
				}
				for r := run + 1; r < 4; r++ {
					st := sSlice[off+r]
					cx := int(ctxTable[st&t1NbrMask]) & 15
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					na := a - t.qe
					var bit uint8
					if na >= 0x8000 && c >= t.qe48 {
						a = na
						c -= t.qe48
						bit = mst & 1
					} else {
						var nextSt uint8
						bit, nextSt, a, c, ct = mq.decodeSlowStateReg(mst, t, na, c, ct)
						mq.states[cx] = nextSt
					}
					if bit != 0 {
						if fastUniform {
							a, c, ct = b.decodeSignMQRegUniform32(stripe+r, colOff, r, mRow0+r*w+xStart, bitMask, mq, a, c, ct)
						} else {
							a, c, ct = b.decodeSignMQReg(xStart, stripe+r, colOff, r, plane, mq, a, c, ct)
						}
					}
				}
				xStart++
			}
			for x := xStart; x < w; x++ {
				off := x << 2
				c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
				colOff := sBase + off
				var mask uint16
				if c0|c1|c2|c3 == 0 {
					na := a - t17.qe
					var agg uint8
					if na >= 0x8000 && c >= t17.qe48 {
						a = na
						c -= t17.qe48
						agg = st17 & 1
					} else {
						agg, st17, a, c, ct = mq.decodeSlowStateReg(st17, t17, na, c, ct)
						t17 = &mqTransitions[st17]
					}
					if agg == 0 {
						continue
					}
					if ct < 4 {
						c, ct = mq.refillReg(c, ct, 4)
					}
					var hi, lo uint8
					hi, a, c, ct = decodeUniformMQReg(a, c, ct)
					lo, a, c, ct = decodeUniformMQReg(a, c, ct)
					run := int(hi<<1 | lo)
					if fastUniform {
						a, c, ct = b.decodeSignMQRegUniform32(stripe+run, colOff, run, mRow0+run*w+x, bitMask, mq, a, c, ct)
					} else {
						a, c, ct = b.decodeSignMQReg(x, stripe+run, colOff, run, plane, mq, a, c, ct)
					}
					mask = uint16(0xf) &^ ((uint16(1) << uint(run+1)) - 1)
				} else {
					mask = ((((^(c0 | (c0 >> 2))) >> 12) & 1) |
						(((^(c1 | (c1 >> 2))) >> 11) & 2) |
						(((^(c2 | (c2 >> 2))) >> 10) & 4) |
						(((^(c3 | (c3 >> 2))) >> 9) & 8))
					if (c0|c1|c2|c3)&t1Visited != 0 {
						sSlice[off] = c0 &^ t1Visited
						sSlice[off+1] = c1 &^ t1Visited
						sSlice[off+2] = c2 &^ t1Visited
						sSlice[off+3] = c3 &^ t1Visited
					}
				}
				if mask == 0 {
					continue
				}
				for r, mi := 0, mRow0+x; r < 4; r, mi = r+1, mi+w {
					if mask&(uint16(1)<<uint(r)) == 0 {
						continue
					}
					st := sSlice[off+(r&3)]
					cx := int(ctxTable[st&t1NbrMask]) & 15
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					na := a - t.qe
					var bit uint8
					if c >= t.qe48 {
						c -= t.qe48
						if na >= 0x8000 {
							a = na
							bit = mst & 1
						} else {
							bit = mst & 1
							nextSt := t.nmps
							if na < t.qe {
								bit ^= 1
								nextSt = t.nlps
							}
							mq.states[cx] = nextSt
							n := (2 - (na >> 14)) & 3
							if n <= ct {
								a = na << n
								c <<= n
								ct -= n
							} else {
								a, c, ct = mq.renormSlowReg(na, c, ct, n)
							}
						}
					} else {
						bit = (mst & 1) ^ 1
						nextSt := t.nlps
						if na < t.qe {
							bit = mst & 1
							nextSt = t.nmps
						}
						mq.states[cx] = nextSt
						n := uint32(t.qeShift) & 15
						if n <= ct {
							a = t.qe << n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
						}
					}
					if bit != 0 {
						if fastUniform {
							a, c, ct = b.decodeSignMQRegUniform32(stripe+r, colOff, r, mi, bitMask, mq, a, c, ct)
						} else {
							a, c, ct = b.decodeSignMQReg(x, stripe+r, colOff, r, plane, mq, a, c, ct)
						}
					}
				}
			}
			b.stripeState[sIdx&255] &^= stripeHasVisited
			continue
		}
		for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
			colOff := sBase + off
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&(t1Sig|t1Visited) != 0 {
					if st&t1Visited != 0 {
						sSlice[off+r] = st &^ t1Visited
					}
					continue
				}
				cx := int(ctxTable[st&t1NbrMask]) & 15
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				var bit uint8
				if na >= 0x8000 && c >= t.qe48 {
					a = na
					c -= t.qe48
					bit = mst & 1
				} else {
					var nextSt uint8
					bit, nextSt, a, c, ct = mq.decodeSlowStateReg(mst, t, na, c, ct)
					mq.states[cx] = nextSt
				}
				if bit != 0 {
					if fastUniform {
						a, c, ct = b.decodeSignMQRegUniform32(stripe+r, colOff, r, mi, bitMask, mq, a, c, ct)
					} else {
						a, c, ct = b.decodeSignMQReg(x, stripe+r, colOff, r, plane, mq, a, c, ct)
					}
				}
			}
		}
		b.stripeState[sIdx&255] &^= stripeHasVisited
	}
	mq.states[17] = st17
	if b.style&CodeBlockSegmentation != 0 {
		if ct < 8 {
			c, ct = mq.refillReg(c, ct, 8)
		}
		var symbol, bit uint8
		for range 4 {
			bit, a, c, ct = decodeUniformMQReg(a, c, ct)
			symbol = symbol<<1 | bit
		}
		mq.a, mq.c, mq.ct = a, c, ct
		if symbol != 10 {
			return FormatError("code-block segmentation symbol")
		}
		return nil
	}
	mq.a, mq.c, mq.ct = a, c, ct
	return nil
}

// encodeSPPMQ 执行标准MQ编码端显著性传播遍并按需累计失真变化量，通过单BCE逆序预检、顺序行预取与CMOV无分支归一化加速
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return 0, 0
	}
	states := b.states
	ctxTable := &blockContexts[b.orientation&3]
	var dBase, dROI float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	fast32 := b.roi == 0 && b.use32
	mag32 := b.mag32
	shift := uint(plane) & 31
	reconF := float64(1)
	if plane > 0 {
		reconF = float64((uint64(1) << shift) | (uint64(1) << (shift - 1)))
	}
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		if fast32 {
			mSlice := mag32[mRow0 : mRow0+rows*w]
			for x := range w {
				off := x << 2
				c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
				if (c0|c1|c2|c3)&t1NbrMask == 0 || (rows == 4 && (c0&c1&c2&c3)&t1Sig != 0) {
					continue
				}
				colOff := sBase + off
				for r, mi := 0, x; r < rows; r, mi = r+1, mi+w {
					st := sSlice[off+(r&3)]
					if st&t1Sig != 0 || st&t1NbrMask == 0 {
						continue
					}
					sSlice[off+(r&3)] = st | t1Visited
					mag := mSlice[mi]
					value := uint8(mag >> shift & 1)
					cx := int(ctxTable[st&t1NbrMask]) & 15
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					qe := t.qe
					na := a - qe
					if value == mst&1 {
						if na >= 0x8000 {
							a = na
							c += qe
						} else {
							n := (2 - (na >> 14)) & 3
							a = na
							addC := qe
							if na < qe {
								a = qe
								addC = 0
								n = uint32(t.qeShift) & 15
							}
							c += addC
							mq.states[cx] = t.nmps
							if n < ct {
								a <<= n
								c <<= n
								ct -= n
							} else {
								a, c, ct = mq.renormEncReg(a, c, ct, n)
							}
						}
					} else {
						n := uint32(t.qeShift) & 15
						a = qe
						var addC uint32
						if na < qe {
							a = na
							addC = qe
							n = (2 - (na >> 14)) & 3
						}
						c += addC
						mq.states[cx] = t.nlps
						if n < ct {
							a <<= n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormEncReg(a, c, ct, n)
						}
					}
					if value != 0 {
						a, c, ct = b.encodeSignMQRegFast32(stripe+r, colOff, r, mag, reconF, mq, a, c, ct, needRates, &dBase)
					}
				}
			}
			continue
		}
		for x, off := 0, 0; x < w; x, off = x+1, off+4 {
			c3 := sSlice[off+3]
			c0, c1, c2 := sSlice[off], sSlice[off+1], sSlice[off+2]
			if (c0|c1|c2|c3)&t1NbrMask == 0 || (rows == 4 && (c0&c1&c2&c3)&t1Sig != 0) {
				continue
			}
			colOff := sBase + off
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+(r&3)]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				sSlice[off+(r&3)] = st | t1Visited
				value := b.magnitudeBit(mi, plane)
				cx := int(ctxTable[st&t1NbrMask]) & 15
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				if value == mst&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					var nextSt uint8
					nextSt, a, c, ct = mq.encodeSlowStateReg(value, mst, t, na, c, ct)
					mq.states[cx] = nextSt
				}
				if value != 0 {
					a, c, ct = b.encodeSignMQReg(stripe+r, colOff, r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
				}
			}
		}
	}
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	return dBase, dROI
}

// encodeSPPRaw 执行旁路编码端显著性传播遍并按需累计失真变化量
// 入参: plane 位平面, writer 旁路位流写入器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPRaw(plane int, writer *packetWriter, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	var dBase, dROI float64
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 || b.stripeUnsig[sIdx&255] == 0 {
			continue
		}
		b.stripeState[sIdx&255] |= stripeHasVisited
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
			if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1NbrMask == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				sSlice[off+r] = st | t1Visited
				value := b.magnitudeBit(mi, plane)
				writer.bit(value)
				if value != 0 {
					b.encodeSignRaw(stripe+r, sBase+off, r, mi, plane, writer, needRates, &dBase, &dROI)
				}
			}
		}
	}
	return dBase, dROI
}

// encodeMRPMQ 执行标准MQ编码端幅度细化遍，按位宽与率失真需求分发至精简专用内核以消除寄存器溢出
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

// encodeMRPMQFast32NoRates 无率失真32位快速编码幅度细化遍，通过单核CMOV无分支MQ、st16寄存器缓存与顺序行预取消除溢出
// 入参: plane 位平面, mq MQ编码器
func (b *codeBlock) encodeMRPMQFast32NoRates(plane int, mq *mqEncoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return
	}
	states := b.states
	mag32 := b.mag32
	shift := uint(plane) & 31
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	st16 := mq.states[16]
	t16 := &mqTransitions[st16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		mSlice := mag32[mRow0 : mRow0+rows*w]
		for x := range w {
			off := x << 2
			c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
			if ((c0&^(c0>>2))|(c1&^(c1>>2))|(c2&^(c2>>2))|(c3&^(c3>>2)))&t1Sig == 0 {
				continue
			}
			for r, mi := 0, x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+(r&3)]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				var cx int
				var mst uint8
				var t *mqTransition
				if st&t1Refined != 0 {
					cx = 16
					mst = st16
					t = t16
				} else {
					cx = (14 + int((uint32(st&t1NbrMask)+255)>>8)) & 15
					mst = mq.states[cx]
					t = &mqTransitions[mst]
					sSlice[off+(r&3)] = st | t1Refined
				}
				value := uint8(mSlice[mi] >> shift & 1)
				qe := t.qe
				na := a - qe
				if value == mst&1 {
					if na >= 0x8000 {
						a = na
						c += qe
					} else {
						n := (2 - (na >> 14)) & 3
						a = na
						addC := qe
						if na < qe {
							a = qe
							addC = 0
							n = uint32(t.qeShift) & 15
						}
						c += addC
						nextSt := t.nmps
						if cx == 16 {
							st16 = nextSt
							t16 = &mqTransitions[st16]
						} else {
							mq.states[cx&15] = nextSt
						}
						if n < ct {
							a <<= n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormEncReg(a, c, ct, n)
						}
					}
				} else {
					n := uint32(t.qeShift) & 15
					a = qe
					var addC uint32
					if na < qe {
						a = na
						addC = qe
						n = (2 - (na >> 14)) & 3
					}
					c += addC
					nextSt := t.nlps
					if cx == 16 {
						st16 = nextSt
						t16 = &mqTransitions[st16]
					} else {
						mq.states[cx&15] = nextSt
					}
					if n < ct {
						a <<= n
						c <<= n
						ct -= n
					} else {
						a, c, ct = mq.renormEncReg(a, c, ct, n)
					}
				}
			}
		}
	}
	mq.states[16] = st16
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
}

// encodeMRPMQFast32Rates 带率失真32位快速编码幅度细化遍，通过单核CMOV无分支MQ、st16寄存器缓存与顺序行预取加速
// 入参: plane 位平面, mq MQ编码器
// 返回: float64 失真变化量
func (b *codeBlock) encodeMRPMQFast32Rates(plane int, mq *mqEncoder) float64 {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return 0
	}
	states := b.states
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
	t16 := &mqTransitions[st16]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		mSlice := mag32[mRow0 : mRow0+rows*w]
		for x := range w {
			off := x << 2
			c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
			if ((c0&^(c0>>2))|(c1&^(c1>>2))|(c2&^(c2>>2))|(c3&^(c3>>2)))&t1Sig == 0 {
				continue
			}
			for r, mi := 0, x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+(r&3)]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				var cx int
				var mst uint8
				var t *mqTransition
				if st&t1Refined != 0 {
					cx = 16
					mst = st16
					t = t16
				} else {
					cx = (14 + int((uint32(st&t1NbrMask)+255)>>8)) & 15
					mst = mq.states[cx]
					t = &mqTransitions[mst]
					sSlice[off+(r&3)] = st | t1Refined
				}
				mag := mSlice[mi]
				value := uint8(mag >> shift & 1)
				qe := t.qe
				na := a - qe
				if value == mst&1 {
					if na >= 0x8000 {
						a = na
						c += qe
					} else {
						n := (2 - (na >> 14)) & 3
						a = na
						addC := qe
						if na < qe {
							a = qe
							addC = 0
							n = uint32(t.qeShift) & 15
						}
						c += addC
						nextSt := t.nmps
						if cx == 16 {
							st16 = nextSt
							t16 = &mqTransitions[st16]
						} else {
							mq.states[cx&15] = nextSt
						}
						if n < ct {
							a <<= n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormEncReg(a, c, ct, n)
						}
					}
				} else {
					n := uint32(t.qeShift) & 15
					a = qe
					var addC uint32
					if na < qe {
						a = na
						addC = qe
						n = (2 - (na >> 14)) & 3
					}
					c += addC
					nextSt := t.nlps
					if cx == 16 {
						st16 = nextSt
						t16 = &mqTransitions[st16]
					} else {
						mq.states[cx&15] = nextSt
					}
					if n < ct {
						a <<= n
						c <<= n
						ct -= n
					} else {
						a, c, ct = mq.renormEncReg(a, c, ct, n)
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

// encodeMRPMQSlow 处理ROI或64位幅度的MQ编码端幅度细化遍
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPMQSlow(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	var dBase, dROI float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
			if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				cx := 14
				if st&t1Refined != 0 {
					cx = 16
				} else if st&t1NbrMask != 0 {
					cx = 15
				}
				value := b.magnitudeBit(mi, plane)
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				if value == mst&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					var nextSt uint8
					nextSt, a, c, ct = mq.encodeSlowStateReg(value, mst, t, na, c, ct)
					mq.states[cx] = nextSt
				}
				if needRates {
					b.addRefineDelta(mi, plane, value, &dBase, &dROI)
				}
				if st&t1Refined == 0 {
					sSlice[off+r] = st | t1Refined
				}
			}
		}
	}
	mq.a, mq.c, mq.ct = a, c, uint8(ct)
	return dBase, dROI
}

// encodeMRPRaw 执行旁路编码端幅度细化遍并按需累计失真变化量
// 入参: plane 位平面, writer 旁路位流写入器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPRaw(plane int, writer *packetWriter, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	var dBase, dROI float64
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
			if (sSlice[off]|sSlice[off+1]|sSlice[off+2]|sSlice[off+3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				value := b.magnitudeBit(mi, plane)
				writer.bit(value)
				if needRates {
					b.addRefineDelta(mi, plane, value, &dBase, &dROI)
				}
				if st&t1Refined == 0 {
					sSlice[off+r] = st | t1Refined
				}
			}
		}
	}
	return dBase, dROI
}

// encodeCUPMQ 执行编码端清理遍并按需累计失真变化量，全寄存器化a/c/ct/st17并提供全零与全显著条带批量快跳
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeCUPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	if w <= 0 || w > 1024 {
		return 0, 0
	}
	states := b.states
	ctxTable := &blockContexts[b.orientation&3]
	var dBase, dROI float64
	a, c, ct := mq.a, mq.c, uint32(mq.ct)
	st17 := mq.states[17]
	t17 := &mqTransitions[st17]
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
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		if b.stripeUnsig[sIdx&255] == 0 {
			if sFlag&stripeHasVisited != 0 {
				for i := range sSlice {
					sSlice[i] &^= t1Visited
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
			}
			continue
		}
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		if rows == 4 {
			if fast32 {
				if sFlag == 0 && b.stripeOr32Valid && b.stripeOr32[sIdx&255]&bitMask32 == 0 {
					st17, t17, a, c, ct = mq.encodeZeroAggBatch(w, st17, t17, a, c, ct)
					continue
				}
				mSlice := mag32[mRow0 : mRow0+4*w]
				m0 := mSlice[:w]
				m1 := mSlice[w : 2*w]
				m2 := mSlice[2*w : 3*w]
				m3 := mSlice[3*w : 4*w]
				xStart := 0
				if sFlag == 0 {
					for xStart < w && (m0[xStart]|m1[xStart]|m2[xStart]|m3[xStart])&bitMask32 == 0 {
						xStart++
					}
					if xStart > 0 {
						st17, t17, a, c, ct = mq.encodeZeroAggBatch(xStart, st17, t17, a, c, ct)
					}
					if xStart == w {
						continue
					}
				}
				for x := xStart; x < w; x++ {
					off := x << 2
					c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
					if (c0|c1|c2|c3)&(t1NbrMask|t1Sig) == 0 {
						mv0, mv1, mv2, mv3 := m0[x], m1[x], m2[x], m3[x]
						if (mv0|mv1|mv2|mv3)&bitMask32 == 0 {
							na := a - t17.qe
							if st17&1 == 0 && na >= 0x8000 {
								a = na
								c += t17.qe
							} else {
								st17, a, c, ct = mq.encodeSlowStateReg(0, st17, t17, na, c, ct)
								t17 = &mqTransitions[st17]
							}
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
						na := a - t17.qe
						if st17&1 == 1 && na >= 0x8000 {
							a = na
							c += t17.qe
						} else {
							st17, a, c, ct = mq.encodeSlowStateReg(1, st17, t17, na, c, ct)
							t17 = &mqTransitions[st17]
						}
						a, c, ct = mq.encodeUniformMQReg(uint8(run>>1), a, c, ct)
						a, c, ct = mq.encodeUniformMQReg(uint8(run&1), a, c, ct)
						colOff := sBase + off
						a, c, ct = b.encodeSignMQRegFast32(stripe+run, colOff, run, mv[run], reconF, mq, a, c, ct, needRates, &dBase)
						for r := run + 1; r < 4; r++ {
							st := sSlice[off+(r&3)]
							value := uint8(mv[r] >> shift & 1)
							cx := int(ctxTable[st&t1NbrMask]) & 15
							mst := mq.states[cx]
							t := &mqTransitions[mst]
							na := a - t.qe
							if value == mst&1 && na >= 0x8000 {
								a = na
								c += t.qe
							} else {
								var nextSt uint8
								nextSt, a, c, ct = mq.encodeSlowStateReg(value, mst, t, na, c, ct)
								mq.states[cx] = nextSt
							}
							if value != 0 {
								a, c, ct = b.encodeSignMQRegFast32(stripe+r, colOff, r, mv[r], reconF, mq, a, c, ct, needRates, &dBase)
							}
						}
						continue
					}
					mask := ((((^(c0 | (c0 >> 2))) >> 12) & 1) |
						(((^(c1 | (c1 >> 2))) >> 11) & 2) |
						(((^(c2 | (c2 >> 2))) >> 10) & 4) |
						(((^(c3 | (c3 >> 2))) >> 9) & 8))
					if (c0|c1|c2|c3)&t1Visited != 0 {
						sSlice[off] = c0 &^ t1Visited
						sSlice[off+1] = c1 &^ t1Visited
						sSlice[off+2] = c2 &^ t1Visited
						sSlice[off+3] = c3 &^ t1Visited
					}
					if mask == 0 {
						continue
					}
					colOff := sBase + off
					for r, mi := 0, x; r < 4; r, mi = r+1, mi+w {
						if mask&(uint16(1)<<uint(r)) == 0 {
							continue
						}
						st := sSlice[off+(r&3)]
						mag := mSlice[mi]
						value := uint8(mag >> shift & 1)
						cx := int(ctxTable[st&t1NbrMask]) & 15
						mst := mq.states[cx]
						t := &mqTransitions[mst]
						qe := t.qe
						na := a - qe
						if value == mst&1 {
							if na >= 0x8000 {
								a = na
								c += qe
							} else {
								n := (2 - (na >> 14)) & 3
								a = na
								addC := qe
								if na < qe {
									a = qe
									addC = 0
									n = uint32(t.qeShift) & 15
								}
								c += addC
								mq.states[cx] = t.nmps
								if n < ct {
									a <<= n
									c <<= n
									ct -= n
								} else {
									a, c, ct = mq.renormEncReg(a, c, ct, n)
								}
							}
						} else {
							n := uint32(t.qeShift) & 15
							a = qe
							var addC uint32
							if na < qe {
								a = na
								addC = qe
								n = (2 - (na >> 14)) & 3
							}
							c += addC
							mq.states[cx] = t.nlps
							if n < ct {
								a <<= n
								c <<= n
								ct -= n
							} else {
								a, c, ct = mq.renormEncReg(a, c, ct, n)
							}
						}
						if value != 0 {
							a, c, ct = b.encodeSignMQRegFast32(stripe+r, colOff, r, mag, reconF, mq, a, c, ct, needRates, &dBase)
						}
					}
				}
				b.stripeState[sIdx&255] &^= stripeHasVisited
				continue
			}
			for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
				c0, c1, c2, c3 := sSlice[off], sSlice[off+1], sSlice[off+2], sSlice[off+3]
				mHead := mRow0 + x
				colOff := sBase + off
				r0 := 0
				mi := mHead
				if (c0|c1|c2|c3)&(t1NbrMask|t1Sig) == 0 {
					run := 0
					for run < 4 && b.magnitudeBit(mHead+run*w, plane) == 0 {
						run++
					}
					if run == 4 {
						na := a - t17.qe
						if st17&1 == 0 && na >= 0x8000 {
							a = na
							c += t17.qe
						} else {
							st17, a, c, ct = mq.encodeSlowStateReg(0, st17, t17, na, c, ct)
							t17 = &mqTransitions[st17]
						}
						continue
					}
					na := a - t17.qe
					if st17&1 == 1 && na >= 0x8000 {
						a = na
						c += t17.qe
					} else {
						st17, a, c, ct = mq.encodeSlowStateReg(1, st17, t17, na, c, ct)
						t17 = &mqTransitions[st17]
					}
					a, c, ct = mq.encodeUniformMQReg(uint8(run>>1), a, c, ct)
					a, c, ct = mq.encodeUniformMQReg(uint8(run&1), a, c, ct)
					mi = mHead + run*w
					a, c, ct = b.encodeSignMQReg(stripe+run, colOff, run, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
					r0 = run + 1
					mi += w
				}
				for r := r0; r < 4; r, mi = r+1, mi+w {
					st := sSlice[off+r]
					if st&(t1Sig|t1Visited) != 0 {
						if st&t1Visited != 0 {
							sSlice[off+r] = st &^ t1Visited
						}
						continue
					}
					value := b.magnitudeBit(mi, plane)
					cx := int(ctxTable[st&t1NbrMask]) & 15
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					na := a - t.qe
					if value == mst&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						var nextSt uint8
						nextSt, a, c, ct = mq.encodeSlowStateReg(value, mst, t, na, c, ct)
						mq.states[cx] = nextSt
					}
					if value != 0 {
						a, c, ct = b.encodeSignMQReg(stripe+r, colOff, r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
					}
				}
			}
			b.stripeState[sIdx&255] &^= stripeHasVisited
			continue
		}
		for x, off := 0, 0; off+3 < len(sSlice); x, off = x+1, off+4 {
			colOff := sBase + off
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := sSlice[off+r]
				if st&(t1Sig|t1Visited) != 0 {
					if st&t1Visited != 0 {
						sSlice[off+r] = st &^ t1Visited
					}
					continue
				}
				var value uint8
				if fast32 {
					value = uint8(mag32[mi] >> shift & 1)
				} else {
					value = b.magnitudeBit(mi, plane)
				}
				cx := int(ctxTable[st&t1NbrMask]) & 15
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				if value == mst&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					var nextSt uint8
					nextSt, a, c, ct = mq.encodeSlowStateReg(value, mst, t, na, c, ct)
					mq.states[cx] = nextSt
				}
				if value != 0 {
					a, c, ct = b.encodeSignMQReg(stripe+r, colOff, r, mi, plane, mq, a, c, ct, needRates, &dBase, &dROI)
				}
			}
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

// decodeSignMQRegUniform32 在统一精度32位模式下全寄存器解码符号并融合邻域更新
// 入参: y 纵坐标, col 当前列首状态索引, r 条带内行号, mi 幅度紧凑索引, bitMask 位平面掩码, mq MQ解码器, a 区间长度, c 64位码寄存器, ct 剩余有效位数
// 返回: uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (b *codeBlock) decodeSignMQRegUniform32(y, col, r, mi int, bitMask uint32, mq *mqDecoder, a uint32, c uint64, ct uint32) (uint32, uint64, uint32) {
	states := b.states
	cur := states[col-4 : col+8]
	_ = cur[11]
	st := cur[4+(r&3)]
	entry := signLUT[(st&0x0f)|((st>>4)&0xf0)]
	cx := int(entry & 15)
	mst := mq.states[cx]
	t := &mqTransitions[mst]
	na := a - t.qe
	var sym uint8
	if c >= t.qe48 {
		c -= t.qe48
		if na >= 0x8000 {
			a = na
			sym = mst & 1
		} else {
			sym = mst & 1
			nextSt := t.nmps
			if na < t.qe {
				sym ^= 1
				nextSt = t.nlps
			}
			mq.states[cx] = nextSt
			n := (2 - (na >> 14)) & 3
			if n <= ct {
				a = na << n
				c <<= n
				ct -= n
			} else {
				a, c, ct = mq.renormSlowReg(na, c, ct, n)
			}
		}
	} else {
		sym = (mst & 1) ^ 1
		nextSt := t.nlps
		if na < t.qe {
			sym = mst & 1
			nextSt = t.nmps
		}
		mq.states[cx] = nextSt
		n := uint32(t.qeShift) & 15
		if n <= ct {
			a = t.qe << n
			c <<= n
			ct -= n
		} else {
			a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
		}
	}
	negative := sym ^ (entry >> 4)
	neg := uint16(negative)
	cur[4+(r&3)] = (st &^ t1Neg) | t1Sig | (neg << 13)
	b.hasSig = true
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	b.mag32[mi] = bitMask
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	switch r & 3 {
	case 0:
		cur[0] |= t1NbrE | (neg << 9)
		cur[1] |= t1NbrNE
		cur[5] |= t1NbrN | (neg << 10)
		cur[8] |= t1NbrW | (neg << 8)
		cur[9] |= t1NbrNW
		if sIdx > 0 && b.style&CodeBlockCausal == 0 {
			upBase := col - b.stripeStride - 4
			up := states[upBase : upBase+12]
			_ = up[11]
			up[3] |= t1NbrSE
			up[7] |= t1NbrS | (neg << 11)
			up[11] |= t1NbrSW
			b.stripeState[(sIdx-1)&255] |= stripeHasNbr
		}
	case 1:
		cur[0] |= t1NbrSE
		cur[1] |= t1NbrE | (neg << 9)
		cur[2] |= t1NbrNE
		cur[4] |= t1NbrS | (neg << 11)
		cur[6] |= t1NbrN | (neg << 10)
		cur[8] |= t1NbrSW
		cur[9] |= t1NbrW | (neg << 8)
		cur[10] |= t1NbrNW
	case 2:
		cur[1] |= t1NbrSE
		cur[2] |= t1NbrE | (neg << 9)
		cur[3] |= t1NbrNE
		cur[5] |= t1NbrS | (neg << 11)
		cur[7] |= t1NbrN | (neg << 10)
		cur[9] |= t1NbrSW
		cur[10] |= t1NbrW | (neg << 8)
		cur[11] |= t1NbrNW
	case 3:
		cur[2] |= t1NbrSE
		cur[3] |= t1NbrE | (neg << 9)
		cur[6] |= t1NbrS | (neg << 11)
		cur[10] |= t1NbrSW
		cur[11] |= t1NbrW | (neg << 8)
		if y+1 < b.height {
			dnBase := col + b.stripeStride - 4
			dn := states[dnBase : dnBase+12]
			_ = dn[11]
			dn[0] |= t1NbrNE
			dn[4] |= t1NbrN | (neg << 10)
			dn[8] |= t1NbrNW
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return a, c, ct
}

// decodeSignMQReg 在系数首次显著时以全寄存器方式通过MQ解码符号并更新紧凑状态、幅度与邻接掩码
// 入参: x 横坐标, y 纵坐标, col 当前列首状态索引, r 条带内行号, plane 位平面, mq MQ解码器, a 区间长度, c 64位码寄存器, ct 剩余有效位数
// 返回: uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (b *codeBlock) decodeSignMQReg(x, y, col, r, plane int, mq *mqDecoder, a uint32, c uint64, ct uint32) (uint32, uint64, uint32) {
	cur := b.states[col-4 : col+8]
	_ = cur[11]
	st := cur[4+r]
	entry := signLUT[(st&0x0f)|((st>>4)&0xf0)]
	cx := int(entry & 15)
	mst := mq.states[cx]
	t := &mqTransitions[mst]
	na := a - t.qe
	var sym uint8
	if c >= t.qe48 {
		c -= t.qe48
		if na >= 0x8000 {
			a = na
			sym = mst & 1
		} else {
			if na < t.qe {
				sym = (mst & 1) ^ 1
				mq.states[cx] = t.nlps
			} else {
				sym = mst & 1
				mq.states[cx] = t.nmps
			}
			n := (2 - (na >> 14)) & 3
			if n <= ct {
				a = na << n
				c <<= n
				ct -= n
			} else {
				a, c, ct = mq.renormSlowReg(na, c, ct, n)
			}
		}
	} else {
		if na < t.qe {
			sym = mst & 1
			mq.states[cx] = t.nmps
		} else {
			sym = (mst & 1) ^ 1
			mq.states[cx] = t.nlps
		}
		n := uint32(t.qeShift) & 15
		if n <= ct {
			a = t.qe << n
			c <<= n
			ct -= n
		} else {
			a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
		}
	}
	negative := sym ^ (entry >> 4)
	cur[4+r] = (st &^ t1Neg) | t1Sig | (uint16(negative) << 13)
	b.hasSig = true
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	mi := y*b.width + x
	if b.uniformLow && b.use32 {
		b.mag32[mi] = uint32(1) << (uint(plane) & 31)
	} else if b.roi == 0 && b.use32 && plane < int(b.precision) {
		b.mag32[mi] = uint32(1) << (uint(plane) & 31)
		b.lowest[mi] = uint8(plane)
	} else {
		if b.roi != 0 && plane >= int(b.roi) {
			b.setROI(mi)
		}
		b.decodeInitMagnitudeBit(mi, plane)
	}
	b.markNeighbors(col, y, uint16(negative))
	return a, c, ct
}

// decodeSignRaw 在系数首次显著时从旁路位流解码符号并初始化幅度与邻接状态
// 入参: x 横坐标, y 纵坐标, col 当前列首状态索引, r 条带内行号, plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeSignRaw(x, y, col, r, plane int, raw *rawBits) error {
	negative, err := raw.bit()
	if err != nil {
		return err
	}
	si := col + r
	newSt := (b.states[si] &^ t1Neg) | t1Sig
	if negative != 0 {
		newSt |= t1Neg
	}
	b.states[si] = newSt
	b.hasSig = true
	b.rowSig[y>>6] |= uint64(1) << (uint(y) & 63)
	mi := y*b.width + x
	if b.roi != 0 && plane >= int(b.roi) {
		b.setROI(mi)
	}
	b.decodeInitMagnitudeBit(mi, plane)
	b.markNeighbors(col, y, uint16(negative))
	return nil
}

// encodeSignMQRegFast32 在无ROI 32位系数首次显著时以全寄存器方式通过MQ编码符号、融合邻域更新并累计失真
// 入参: y 纵坐标, col 当前列首状态索引, r 条带内行号, mag 32位幅度值, reconF 当前位平面重建值, mq MQ编码器, a 区间长度, c 码寄存器, ct 剩余有效位数, needRates 是否累计失真, dBase 非ROI失真累计地址
// 返回: uint32 更新后的区间长度, uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (b *codeBlock) encodeSignMQRegFast32(y, col, r int, mag uint32, reconF float64, mq *mqEncoder, a, c, ct uint32, needRates bool, dBase *float64) (uint32, uint32, uint32) {
	states := b.states
	cur := states[col-4 : col+8]
	_ = cur[11]
	st := cur[4+(r&3)]
	entry := signLUT[(st&0x0f)|((st>>4)&0xf0)]
	negative := uint8((st >> 13) & 1)
	cx := int(entry & 15)
	sym := negative ^ (entry >> 4)
	mst := mq.states[cx]
	t := &mqTransitions[mst]
	qe := t.qe
	na := a - qe
	if sym == mst&1 {
		if na >= 0x8000 {
			a = na
			c += qe
		} else {
			n := (2 - (na >> 14)) & 3
			a = na
			addC := qe
			if na < qe {
				a = qe
				addC = 0
				n = uint32(t.qeShift) & 15
			}
			c += addC
			mq.states[cx] = t.nmps
			if n < ct {
				a <<= n
				c <<= n
				ct -= n
			} else {
				a, c, ct = mq.renormEncReg(a, c, ct, n)
			}
		}
	} else {
		n := uint32(t.qeShift) & 15
		a = qe
		var addC uint32
		if na < qe {
			a = na
			addC = qe
			n = (2 - (na >> 14)) & 3
		}
		c += addC
		mq.states[cx] = t.nlps
		if n < ct {
			a <<= n
			c <<= n
			ct -= n
		} else {
			a, c, ct = mq.renormEncReg(a, c, ct, n)
		}
	}
	cur[4+(r&3)] = st | t1Sig
	if needRates {
		oldErr := float64(mag)
		newErr := oldErr - reconF
		*dBase += (newErr - oldErr) * (newErr + oldErr)
	}
	neg := uint16(negative)
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	switch r & 3 {
	case 0:
		cur[0] |= t1NbrE | (neg << 9)
		cur[1] |= t1NbrNE
		cur[5] |= t1NbrN | (neg << 10)
		cur[8] |= t1NbrW | (neg << 8)
		cur[9] |= t1NbrNW
		if sIdx > 0 && b.style&CodeBlockCausal == 0 {
			upBase := col - b.stripeStride - 4
			up := states[upBase : upBase+12]
			_ = up[11]
			up[3] |= t1NbrSE
			up[7] |= t1NbrS | (neg << 11)
			up[11] |= t1NbrSW
			b.stripeState[(sIdx-1)&255] |= stripeHasNbr
		}
	case 1:
		cur[0] |= t1NbrSE
		cur[1] |= t1NbrE | (neg << 9)
		cur[2] |= t1NbrNE
		cur[4] |= t1NbrS | (neg << 11)
		cur[6] |= t1NbrN | (neg << 10)
		cur[8] |= t1NbrSW
		cur[9] |= t1NbrW | (neg << 8)
		cur[10] |= t1NbrNW
	case 2:
		cur[1] |= t1NbrSE
		cur[2] |= t1NbrE | (neg << 9)
		cur[3] |= t1NbrNE
		cur[5] |= t1NbrS | (neg << 11)
		cur[7] |= t1NbrN | (neg << 10)
		cur[9] |= t1NbrSW
		cur[10] |= t1NbrW | (neg << 8)
		cur[11] |= t1NbrNW
	case 3:
		cur[2] |= t1NbrSE
		cur[3] |= t1NbrE | (neg << 9)
		cur[6] |= t1NbrS | (neg << 11)
		cur[10] |= t1NbrSW
		cur[11] |= t1NbrW | (neg << 8)
		if y+1 < b.height {
			dnBase := col + b.stripeStride - 4
			dn := states[dnBase : dnBase+12]
			_ = dn[11]
			dn[0] |= t1NbrNE
			dn[4] |= t1NbrN | (neg << 10)
			dn[8] |= t1NbrNW
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
	return a, c, ct
}

// encodeSignMQReg 在系数首次显著时以全寄存器方式通过MQ编码符号并按需累计失真变化量
// 入参: y 纵坐标, col 当前列首状态索引, r 条带内行号, mi 幅度紧凑索引, plane 位平面, mq MQ编码器, a 区间长度, c 码寄存器, ct 剩余有效位数, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
// 返回: uint32 更新后的区间长度, uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (b *codeBlock) encodeSignMQReg(y, col, r, mi, plane int, mq *mqEncoder, a, c, ct uint32, needRates bool, dBase, dROI *float64) (uint32, uint32, uint32) {
	cur := b.states[col-4 : col+8]
	_ = cur[11]
	st := cur[4+r]
	entry := signLUT[(st&0x0f)|((st>>4)&0xf0)]
	negative := uint8((st >> 13) & 1)
	cx := int(entry & 15)
	sym := negative ^ (entry >> 4)
	mst := mq.states[cx]
	t := &mqTransitions[mst]
	na := a - t.qe
	if sym == mst&1 && na >= 0x8000 {
		a = na
		c += t.qe
	} else {
		var nextSt uint8
		nextSt, a, c, ct = mq.encodeSlowStateReg(sym, mst, t, na, c, ct)
		mq.states[cx] = nextSt
	}
	cur[4+r] = st | t1Sig
	if needRates {
		b.addSignDelta(mi, plane, dBase, dROI)
	}
	b.markNeighbors(col, y, uint16(negative))
	return a, c, ct
}

// encodeSignRaw 在系数首次显著时向旁路位流编码符号并按需累计失真变化量
// 入参: y 纵坐标, col 当前列首状态索引, r 条带内行号, mi 幅度紧凑索引, plane 位平面, writer 旁路位流写入器, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) encodeSignRaw(y, col, r, mi, plane int, writer *packetWriter, needRates bool, dBase, dROI *float64) {
	si := col + r
	st := b.states[si]
	negative := uint8(0)
	if st&t1Neg != 0 {
		negative = 1
	}
	writer.bit(negative)
	b.states[si] = st | t1Sig
	if needRates {
		b.addSignDelta(mi, plane, dBase, dROI)
	}
	b.markNeighbors(col, y, uint16(negative))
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

// markNeighbors 利用条带列优先紧凑布局与前置边界证明消除BCE，更新8邻域显著与符号位及条带聚合状态
// 入参: col 当前列首状态索引, y 纵坐标, neg 负号位（0或1）
func (b *codeBlock) markNeighbors(col, y int, neg uint16) {
	states := b.states
	sIdx := y >> 2
	b.stripeState[sIdx&255] |= stripeHasSig | stripeHasNbr
	b.stripeUnsig[sIdx&255]--
	cur := states[col-4 : col+8]
	_ = cur[11]
	switch y & 3 {
	case 0:
		cur[0] |= t1NbrE | (neg << 9)
		cur[1] |= t1NbrNE
		cur[5] |= t1NbrN | (neg << 10)
		cur[8] |= t1NbrW | (neg << 8)
		cur[9] |= t1NbrNW
		if sIdx > 0 && b.style&CodeBlockCausal == 0 {
			upBase := col - b.stripeStride - 4
			up := states[upBase : upBase+12]
			_ = up[11]
			up[3] |= t1NbrSE
			up[7] |= t1NbrS | (neg << 11)
			up[11] |= t1NbrSW
			b.stripeState[(sIdx-1)&255] |= stripeHasNbr
		}
	case 1:
		cur[0] |= t1NbrSE
		cur[1] |= t1NbrE | (neg << 9)
		cur[2] |= t1NbrNE
		cur[4] |= t1NbrS | (neg << 11)
		cur[6] |= t1NbrN | (neg << 10)
		cur[8] |= t1NbrSW
		cur[9] |= t1NbrW | (neg << 8)
		cur[10] |= t1NbrNW
	case 2:
		cur[1] |= t1NbrSE
		cur[2] |= t1NbrE | (neg << 9)
		cur[3] |= t1NbrNE
		cur[5] |= t1NbrS | (neg << 11)
		cur[7] |= t1NbrN | (neg << 10)
		cur[9] |= t1NbrSW
		cur[10] |= t1NbrW | (neg << 8)
		cur[11] |= t1NbrNW
	case 3:
		cur[2] |= t1NbrSE
		cur[3] |= t1NbrE | (neg << 9)
		cur[6] |= t1NbrS | (neg << 11)
		cur[10] |= t1NbrSW
		cur[11] |= t1NbrW | (neg << 8)
		if y+1 < b.height {
			dnBase := col + b.stripeStride - 4
			dn := states[dnBase : dnBase+12]
			_ = dn[11]
			dn[0] |= t1NbrNE
			dn[4] |= t1NbrN | (neg << 10)
			dn[8] |= t1NbrNW
			b.stripeState[(sIdx+1)&255] |= stripeHasNbr
		}
	}
}

// coefficient 返回有符号系数，可使用未解码区间的中点重建
// 入参: index 系数紧凑索引, midpoint 是否使用中点
// 返回: int64 系数
func (b *codeBlock) coefficient(index int, midpoint bool) int64 {
	y, x := index/b.width, index%b.width
	st := b.states[b.stateIndex(x, y)]
	if st&t1Sig == 0 {
		return 0
	}
	var v uint64
	if b.use32 {
		v = uint64(b.mag32[index])
	} else {
		v = b.magnitude[index]
	}
	if v == 0 {
		return 0
	}
	if midpoint {
		low := b.commonLow
		if !b.uniformLow {
			low = b.lowest[index]
		}
		if low > 0 {
			v |= uint64(1) << (low - 1)
		}
	}
	if st&t1Neg != 0 {
		return -int64(v)
	}
	return int64(v)
}
