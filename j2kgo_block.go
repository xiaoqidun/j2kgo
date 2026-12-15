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

// 4行条带级聚合标志，用于整条全零快跳
const (
	stripeHasNbr uint8 = 1 << iota
	stripeHasSig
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
	lowest        []uint8
	rowSig        [16]uint64
	stripeState   [256]uint8
	roiBits       [64]uint64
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
	byteOffset := 0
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
			mq := newMQEncoder()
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
					dBase, dROI = b.encodeCUPMQ(plane, &mq, needRates, pass > 0)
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
		result.segments = append(result.segments, blockSegment{data: data, passes: count})
		first += count
	}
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
				if err := b.decodeCUPMQ(plane, &mq, pass > 0); err != nil {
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

// decodeSPPMQ 执行标准MQ解码端显著性传播遍，利用条带列优先紧凑布局跳过全零条带与无邻接空列并内联归一化
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSPPMQ(plane int, mq *mqDecoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	ctxTable := &blockContexts[b.orientation&3]
	a, c, ct := mq.a, mq.c, mq.ct
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		rows := min(4, h-stripe)
		for off := 0; off+3 < len(sSlice); off += 4 {
			col := sSlice[off : off+4]
			if (col[0]|col[1]|col[2]|col[3])&t1NbrMask == 0 {
				continue
			}
			x := off >> 2
			colOff := sBase + off
			for r := range rows {
				st := col[r]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				col[r] = st | t1Visited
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
						if na < t.qe {
							bit = (mst & 1) ^ 1
							mq.states[cx] = t.nlps
						} else {
							bit = mst & 1
							mq.states[cx] = t.nmps
						}
						n := 2 - (na >> 14)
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
						bit = mst & 1
						mq.states[cx] = t.nmps
					} else {
						bit = (mst & 1) ^ 1
						mq.states[cx] = t.nlps
					}
					n := uint32(t.qeShift)
					if n <= ct {
						a = t.qe << n
						c <<= n
						ct -= n
					} else {
						a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
					}
				}
				if bit != 0 {
					a, c, ct = b.decodeSignMQReg(x, stripe+r, colOff, r, plane, mq, a, c, ct)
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
		if b.stripeState[sIdx&255]&stripeHasNbr == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		rows := min(4, h-stripe)
		for off := 0; off+3 < len(sSlice); off += 4 {
			col := sSlice[off : off+4]
			if (col[0]|col[1]|col[2]|col[3])&t1NbrMask == 0 {
				continue
			}
			x := off >> 2
			colOff := sBase + off
			for r := range rows {
				st := col[r]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				col[r] = st | t1Visited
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

// decodeMRPMQ 执行标准MQ解码端幅度细化遍，寄存器化s14/s15/s16并在统一精度下省去逐像素lowest写入
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQ(plane int, mq *mqDecoder) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	a, c, ct := mq.a, mq.c, mq.ct
	st14 := mq.states[14]
	st15 := mq.states[15]
	st16 := mq.states[16]
	t14 := &mqTransitions[st14]
	t15 := &mqTransitions[st15]
	t16 := &mqTransitions[st16]
	if b.uniformLow && b.use32 {
		mag32 := b.mag32
		bitMask := uint32(1) << plane
		for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
			if b.stripeState[sIdx&255]&stripeHasSig == 0 {
				continue
			}
			sBase := sIdx*stride + 4
			sSlice := states[sBase : sBase+w*4]
			mRow0 := stripe * w
			rows := min(4, h-stripe)
			mSlice := mag32[mRow0 : mRow0+rows*w]
			for off := 0; off+3 < len(sSlice); off += 4 {
				col := sSlice[off : off+4]
				c0, c1, c2, c3 := col[0], col[1], col[2], col[3]
				if ((c0&^(c0>>2))|(c1&^(c1>>2))|(c2&^(c2>>2))|(c3&^(c3>>2)))&t1Sig == 0 {
					continue
				}
				for r, mi := 0, off>>2; r < rows; r, mi = r+1, mi+w {
					st := col[r]
					if st&(t1Sig|t1Visited) != t1Sig {
						continue
					}
					var bit uint8
					if st&t1Refined != 0 {
						na := a - t16.qe
						if c >= t16.qe48 {
							c -= t16.qe48
							if na >= 0x8000 {
								a = na
								bit = st16 & 1
							} else {
								if na < t16.qe {
									bit = (st16 & 1) ^ 1
									st16 = t16.nlps
								} else {
									bit = st16 & 1
									st16 = t16.nmps
								}
								t16 = &mqTransitions[st16]
								n := 2 - (na >> 14)
								if n <= ct {
									a = na << n
									c <<= n
									ct -= n
								} else {
									a, c, ct = mq.renormSlowReg(na, c, ct, n)
								}
							}
						} else {
							if na < t16.qe {
								bit = st16 & 1
								st16 = t16.nmps
							} else {
								bit = (st16 & 1) ^ 1
								st16 = t16.nlps
							}
							n := uint32(t16.qeShift)
							a = t16.qe
							t16 = &mqTransitions[st16]
							if n <= ct {
								a <<= n
								c <<= n
								ct -= n
							} else {
								a, c, ct = mq.renormSlowReg(a, c, ct, n)
							}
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
						col[r] = st | t1Refined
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
						col[r] = st | t1Refined
					}
					if bit != 0 {
						mSlice[mi] |= bitMask
					}
				}
			}
		}
		mq.a, mq.c, mq.ct = a, c, ct
		mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
		return
	}
	if b.roi == 0 && b.use32 && plane < int(b.precision) {
		mag32, lowest := b.mag32, b.lowest
		bitMask := uint32(1) << plane
		low := uint8(plane)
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
			for off := 0; off+3 < len(sSlice); off += 4 {
				col := sSlice[off : off+4]
				c0, c1, c2, c3 := col[0], col[1], col[2], col[3]
				if ((c0&^(c0>>2))|(c1&^(c1>>2))|(c2&^(c2>>2))|(c3&^(c3>>2)))&t1Sig == 0 {
					continue
				}
				for r, mi := 0, off>>2; r < rows; r, mi = r+1, mi+w {
					st := col[r]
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
						col[r] = st | t1Refined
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
						col[r] = st | t1Refined
					}
					if bit != 0 {
						mSlice[mi] |= bitMask
					}
					lSlice[mi] = low
				}
			}
		}
		mq.a, mq.c, mq.ct = a, c, ct
		mq.states[14], mq.states[15], mq.states[16] = st14, st15, st16
		return
	}
	if b.roi == 0 && !b.use32 && plane < int(b.precision) {
		mag64, lowest := b.magnitude, b.lowest
		bitMask := uint64(1) << plane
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
				col := sSlice[off : off+4]
				if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
					continue
				}
				for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
					st := col[r]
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
						col[r] = st | t1Refined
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
						col[r] = st | t1Refined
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
			col := sSlice[off : off+4]
			if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
				st := col[r]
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
					col[r] = st | t1Refined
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
					col[r] = st | t1Refined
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
		bit := uint32(1) << plane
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
				col := sSlice[off : off+4]
				if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
					continue
				}
				for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
					st := col[r]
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
						col[r] = st | t1Refined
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
			col := sSlice[off : off+4]
			if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+(off>>2); r < rows; r, mi = r+1, mi+w {
				st := col[r]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				value, err := raw.bit()
				if err != nil {
					return err
				}
				b.decodeStoreMagnitudeBit(mi, plane, value)
				if st&t1Refined == 0 {
					col[r] = st | t1Refined
				}
			}
		}
	}
	return nil
}

// decodeCUPMQ 执行解码端清理遍，使用无状态cx=18内联解码、全程寄存器化st17与条带列优先紧凑布局
// 入参: plane 位平面, mq MQ解码器, clearVisited 是否清除遍历标志
// 返回: error 错误信息
func (b *codeBlock) decodeCUPMQ(plane int, mq *mqDecoder, clearVisited bool) error {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	ctxTable := &blockContexts[b.orientation&3]
	a, c, ct := mq.a, mq.c, mq.ct
	st17 := mq.states[17]
	t17 := &mqTransitions[st17]
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		rows := min(4, h-stripe)
		if rows == 4 {
			xStart := 0
			if b.stripeState[sIdx&255] == 0 {
				for xStart < w {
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
				colOff := sBase + xStart*4
				col := sSlice[xStart*4 : xStart*4+4]
				a, c, ct = b.decodeSignMQReg(xStart, stripe+run, colOff, run, plane, mq, a, c, ct)
				for r := uint(run + 1); r < 4; r++ {
					st := col[r]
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
						a, c, ct = b.decodeSignMQReg(xStart, stripe+int(r), colOff, int(r), plane, mq, a, c, ct)
					}
				}
				xStart++
			}
			for off := xStart * 4; off+3 < len(sSlice); off += 4 {
				col := sSlice[off : off+4]
				x := off >> 2
				colOff := sBase + off
				r0 := uint(0)
				if col[0]|col[1]|col[2]|col[3] == 0 {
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
					a, c, ct = b.decodeSignMQReg(x, stripe+run, colOff, run, plane, mq, a, c, ct)
					r0 = uint(run + 1)
				}
				for r := r0; r < 4; r++ {
					st := col[r]
					if st&(t1Sig|t1Visited) != 0 {
						if clearVisited && st&t1Visited != 0 {
							col[r] = st &^ t1Visited
						}
						continue
					}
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
							if na < t.qe {
								bit = (mst & 1) ^ 1
								mq.states[cx] = t.nlps
							} else {
								bit = mst & 1
								mq.states[cx] = t.nmps
							}
							n := 2 - (na >> 14)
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
							bit = mst & 1
							mq.states[cx] = t.nmps
						} else {
							bit = (mst & 1) ^ 1
							mq.states[cx] = t.nlps
						}
						n := uint32(t.qeShift)
						if n <= ct {
							a = t.qe << n
							c <<= n
							ct -= n
						} else {
							a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
						}
					}
					if bit != 0 {
						a, c, ct = b.decodeSignMQReg(x, stripe+int(r), colOff, int(r), plane, mq, a, c, ct)
					}
				}
			}
			continue
		}
		for off := 0; off+3 < len(sSlice); off += 4 {
			col := sSlice[off : off+4]
			x := off >> 2
			colOff := sBase + off
			for r := range rows {
				st := col[r]
				if st&(t1Sig|t1Visited) != 0 {
					if clearVisited && st&t1Visited != 0 {
						col[r] = st &^ t1Visited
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
					a, c, ct = b.decodeSignMQReg(x, stripe+r, colOff, r, plane, mq, a, c, ct)
				}
			}
		}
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

// encodeSPPMQ 执行标准MQ编码端显著性传播遍并按需累计失真变化量，跳过全零条带与无邻接空列
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	ctxTable := &blockContexts[b.orientation]
	var dBase, dROI float64
	a, c := mq.a, mq.c
	fast32 := b.roi == 0 && b.use32
	mag32 := b.mag32
	shift := uint(plane)
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx]&stripeHasNbr == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		_ = sSlice[w*4-1]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x := 0; x < w; x++ {
			off := x * 4
			col := sSlice[off : off+4]
			if (col[0]|col[1]|col[2]|col[3])&t1NbrMask == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := col[r]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				col[r] = st | t1Visited
				var value uint8
				if fast32 {
					value = uint8(mag32[mi] >> shift & 1)
				} else {
					value = b.magnitudeBit(mi, plane)
				}
				cx := int(ctxTable[st&t1NbrMask])
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				if value == mst&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					a, c = mq.encodeSlowReg(cx, value, mst, t, na, c)
				}
				if value != 0 {
					mq.a, mq.c = a, c
					b.encodeSignMQ(stripe+r, sBase+off, r, mi, plane, mq, needRates, &dBase, &dROI)
					a, c = mq.a, mq.c
				}
			}
		}
	}
	mq.a, mq.c = a, c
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
		if b.stripeState[sIdx]&stripeHasNbr == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		_ = sSlice[w*4-1]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x := 0; x < w; x++ {
			off := x * 4
			col := sSlice[off : off+4]
			if (col[0]|col[1]|col[2]|col[3])&t1NbrMask == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := col[r]
				if st&t1Sig != 0 || st&t1NbrMask == 0 {
					continue
				}
				col[r] = st | t1Visited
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

// encodeMRPMQ 执行标准MQ编码端幅度细化遍并按需累计失真变化量，跳过全零条带与空列
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	var dBase, dROI float64
	a, c := mq.a, mq.c
	if b.roi == 0 && b.use32 && !needRates {
		mag32 := b.mag32
		shift := uint(plane)
		for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
			if b.stripeState[sIdx]&stripeHasSig == 0 {
				continue
			}
			sBase := sIdx*stride + 4
			sSlice := states[sBase : sBase+w*4]
			_ = sSlice[w*4-1]
			mRow0 := stripe * w
			rows := min(4, h-stripe)
			for x := 0; x < w; x++ {
				col := sSlice[x*4 : x*4+4]
				if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
					continue
				}
				for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
					st := col[r]
					if st&(t1Sig|t1Visited) != t1Sig {
						continue
					}
					cx := 14
					if st&t1Refined != 0 {
						cx = 16
					} else if st&t1NbrMask != 0 {
						cx = 15
					}
					value := uint8(mag32[mi] >> shift & 1)
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					na := a - t.qe
					if value == mst&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						a, c = mq.encodeSlowReg(cx, value, mst, t, na, c)
					}
					if st&t1Refined == 0 {
						col[r] = st | t1Refined
					}
				}
			}
		}
		mq.a, mq.c = a, c
		return 0, 0
	}
	if b.roi == 0 && b.use32 && needRates {
		mag32 := b.mag32
		shift := uint(plane)
		lowMask := (uint32(1) << shift) - 1
		stepF := float64(uint64(1) << shift)
		var halfF float64
		if plane > 0 {
			halfF = float64(uint64(1) << (shift - 1))
		}
		for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
			if b.stripeState[sIdx]&stripeHasSig == 0 {
				continue
			}
			sBase := sIdx*stride + 4
			sSlice := states[sBase : sBase+w*4]
			_ = sSlice[w*4-1]
			mRow0 := stripe * w
			rows := min(4, h-stripe)
			for x := 0; x < w; x++ {
				col := sSlice[x*4 : x*4+4]
				if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
					continue
				}
				for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
					st := col[r]
					if st&(t1Sig|t1Visited) != t1Sig {
						continue
					}
					cx := 14
					if st&t1Refined != 0 {
						cx = 16
					} else if st&t1NbrMask != 0 {
						cx = 15
					}
					mag := mag32[mi]
					value := uint8(mag >> shift & 1)
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					na := a - t.qe
					if value == mst&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						a, c = mq.encodeSlowReg(cx, value, mst, t, na, c)
					}
					rVal := float64(mag & lowMask)
					eOld := rVal
					if value == 0 {
						eOld -= stepF
					}
					eNew := rVal - halfF
					dBase += (eNew - eOld) * (eNew + eOld)
					if st&t1Refined == 0 {
						col[r] = st | t1Refined
					}
				}
			}
		}
		mq.a, mq.c = a, c
		return dBase, 0
	}
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		if b.stripeState[sIdx]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		_ = sSlice[w*4-1]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x := 0; x < w; x++ {
			col := sSlice[x*4 : x*4+4]
			if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := col[r]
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
					a, c = mq.encodeSlowReg(cx, value, mst, t, na, c)
				}
				if needRates {
					b.addRefineDelta(mi, plane, value, &dBase, &dROI)
				}
				if st&t1Refined == 0 {
					col[r] = st | t1Refined
				}
			}
		}
	}
	mq.a, mq.c = a, c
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
		if b.stripeState[sIdx]&stripeHasSig == 0 {
			continue
		}
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		_ = sSlice[w*4-1]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		for x := 0; x < w; x++ {
			col := sSlice[x*4 : x*4+4]
			if (col[0]|col[1]|col[2]|col[3])&t1Sig == 0 {
				continue
			}
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := col[r]
				if st&(t1Sig|t1Visited) != t1Sig {
					continue
				}
				value := b.magnitudeBit(mi, plane)
				writer.bit(value)
				if needRates {
					b.addRefineDelta(mi, plane, value, &dBase, &dROI)
				}
				if st&t1Refined == 0 {
					col[r] = st | t1Refined
				}
			}
		}
	}
	return dBase, dROI
}

// encodeCUPMQ 执行编码端清理遍并按需累计失真变化量，将MQ区间寄存器化
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量, clearVisited 是否清除遍历标志
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeCUPMQ(plane int, mq *mqEncoder, needRates, clearVisited bool) (float64, float64) {
	w, h, stride := b.width, b.height, b.stripeStride
	states := b.states
	ctxTable := &blockContexts[b.orientation]
	var dBase, dROI float64
	a, c := mq.a, mq.c
	fast32 := b.roi == 0 && b.use32
	mag32 := b.mag32
	shift := uint(plane)
	bitMask32 := uint32(1) << shift
	for stripe, sIdx := 0, 0; stripe < h; stripe, sIdx = stripe+4, sIdx+1 {
		sBase := sIdx*stride + 4
		sSlice := states[sBase : sBase+w*4]
		_ = sSlice[w*4-1]
		mRow0 := stripe * w
		rows := min(4, h-stripe)
		if rows == 4 {
			for x := 0; x < w; x++ {
				off := x * 4
				col := sSlice[off : off+4]
				mHead := mRow0 + x
				r0 := 0
				mi := mHead
				if (col[0]|col[1]|col[2]|col[3])&(t1NbrMask|t1Sig) == 0 {
					run := 0
					if fast32 {
						if mag32[mHead]&bitMask32 == 0 {
							run = 1
							if mag32[mHead+w]&bitMask32 == 0 {
								run = 2
								if mag32[mHead+2*w]&bitMask32 == 0 {
									run = 3
									if mag32[mHead+3*w]&bitMask32 == 0 {
										run = 4
									}
								}
							}
						}
					} else {
						for run < 4 && b.magnitudeBit(mHead+run*w, plane) == 0 {
							run++
						}
					}
					if run == 4 {
						mst := mq.states[17]
						t := &mqTransitions[mst]
						na := a - t.qe
						if mst&1 == 0 && na >= 0x8000 {
							a = na
							c += t.qe
						} else {
							a, c = mq.encodeSlowReg(17, 0, mst, t, na, c)
						}
						continue
					}
					mq.a, mq.c = a, c
					mq.encode(17, 1)
					mq.encode(18, uint8(run>>1))
					mq.encode(18, uint8(run&1))
					mi = mHead + run*w
					b.encodeSignMQ(stripe+run, sBase+off, run, mi, plane, mq, needRates, &dBase, &dROI)
					a, c = mq.a, mq.c
					r0 = run + 1
					mi += w
				}
				for r := r0; r < 4; r, mi = r+1, mi+w {
					st := col[r]
					if st&(t1Sig|t1Visited) != 0 {
						if clearVisited && st&t1Visited != 0 {
							col[r] = st &^ t1Visited
						}
						continue
					}
					var value uint8
					if fast32 {
						value = uint8(mag32[mi] >> shift & 1)
					} else {
						value = b.magnitudeBit(mi, plane)
					}
					cx := int(ctxTable[st&t1NbrMask])
					mst := mq.states[cx]
					t := &mqTransitions[mst]
					na := a - t.qe
					if value == mst&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						a, c = mq.encodeSlowReg(cx, value, mst, t, na, c)
					}
					if value != 0 {
						mq.a, mq.c = a, c
						b.encodeSignMQ(stripe+r, sBase+off, r, mi, plane, mq, needRates, &dBase, &dROI)
						a, c = mq.a, mq.c
					}
				}
			}
			continue
		}
		for x := 0; x < w; x++ {
			off := x * 4
			col := sSlice[off : off+4]
			for r, mi := 0, mRow0+x; r < rows; r, mi = r+1, mi+w {
				st := col[r]
				if st&(t1Sig|t1Visited) != 0 {
					if clearVisited && st&t1Visited != 0 {
						col[r] = st &^ t1Visited
					}
					continue
				}
				var value uint8
				if fast32 {
					value = uint8(mag32[mi] >> shift & 1)
				} else {
					value = b.magnitudeBit(mi, plane)
				}
				cx := int(ctxTable[st&t1NbrMask])
				mst := mq.states[cx]
				t := &mqTransitions[mst]
				na := a - t.qe
				if value == mst&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					a, c = mq.encodeSlowReg(cx, value, mst, t, na, c)
				}
				if value != 0 {
					mq.a, mq.c = a, c
					b.encodeSignMQ(stripe+r, sBase+off, r, mi, plane, mq, needRates, &dBase, &dROI)
					a, c = mq.a, mq.c
				}
			}
		}
	}
	mq.a, mq.c = a, c
	if b.style&CodeBlockSegmentation != 0 {
		mq.encode(18, 1)
		mq.encode(18, 0)
		mq.encode(18, 1)
		mq.encode(18, 0)
	}
	return dBase, dROI
}

// decodeSignMQReg 在系数首次显著时以全寄存器方式通过MQ解码符号并更新紧凑状态、幅度与邻接掩码
// 入参: x 横坐标, y 纵坐标, col 当前列首状态索引, r 条带内行号, plane 位平面, mq MQ解码器, a 区间长度, c 64位码寄存器, ct 剩余有效位数
// 返回: uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (b *codeBlock) decodeSignMQReg(x, y, col, r, plane int, mq *mqDecoder, a uint32, c uint64, ct uint32) (uint32, uint64, uint32) {
	si := col + r
	st := b.states[si]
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
			n := 2 - (na >> 14)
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
		n := uint32(t.qeShift)
		if n <= ct {
			a = t.qe << n
			c <<= n
			ct -= n
		} else {
			a, c, ct = mq.renormSlowReg(t.qe, c, ct, n)
		}
	}
	negative := sym ^ (entry >> 4)
	b.states[si] = (st &^ t1Neg) | t1Sig | (uint16(negative) << 13)
	b.hasSig = true
	b.rowSig[(y>>6)&15] |= uint64(1) << (uint(y) & 63)
	mi := y*b.width + x
	if b.uniformLow && b.use32 {
		b.mag32[mi] = uint32(1) << plane
	} else if b.roi == 0 && b.use32 && plane < int(b.precision) {
		b.mag32[mi] = uint32(1) << plane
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

// encodeSignMQ 在系数首次显著时通过MQ编码符号并按需累计失真变化量
// 入参: y 纵坐标, col 当前列首状态索引, r 条带内行号, mi 幅度紧凑索引, plane 位平面, mq MQ编码器, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) encodeSignMQ(y, col, r, mi, plane int, mq *mqEncoder, needRates bool, dBase, dROI *float64) {
	si := col + r
	st := b.states[si]
	entry := signLUT[(st&0x0f)|((st>>4)&0xf0)]
	negative := uint8(0)
	if st&t1Neg != 0 {
		negative = 1
	}
	mq.encode(int(entry&15), negative^(entry>>4))
	b.states[si] = st | t1Sig
	if needRates {
		b.addSignDelta(mi, plane, dBase, dROI)
	}
	b.markNeighbors(col, y, uint16(negative))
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
