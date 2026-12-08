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

// 码块系数的显著性、符号、遍历、细化、ROI及4像素列聚合状态
const (
	blockSignificant uint8 = 1 << iota
	blockNegative
	blockVisited
	blockRefined
	blockROI
	blockColHasNbr
	blockColHasSig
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

// codeBlock 保存系数幅度、符号与逐遍编解码状态
type codeBlock struct {
	width, height int
	orientation   bandOrientation
	style         CodeBlockStyle
	roi           uint8
	precision     uint8
	use32         bool
	hasSig        bool
	mag32         []uint32
	magnitude     []uint64
	state         []uint8
	flags         []uint8
	lowest        []uint8
	neighbors     []uint8
	rowSig        [16]uint64
}

// blockContexts 保存各子带方向和邻接显著状态对应的上下文索引
var blockContexts = makeBlockContexts()

// signContribTable 将标志位低2位映射为符号贡献值
var signContribTable = [4]int8{0, 1, 0, -1}

// signContextTable 预计算水平与垂直符号贡献组合对应的上下文及预测位
var signContextTable = makeSignContextTable()

// reuseCodeBlock 校验码块参数，按位宽选择幅度缓冲并清空状态缓冲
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
	if buffer == nil || cap(buffer.mag32) < n || cap(buffer.state) < 3*n {
		buffer = newBlockBuffer(n)
	}
	state := buffer.state[:3*n]
	flags := state[:n:n]
	lowest := state[n : 2*n : 2*n]
	neighbors := state[2*n : 3*n : 3*n]
	clear(flags)
	clear(neighbors)
	mag32 := buffer.mag32[:n]
	mag64 := buffer.magnitude
	if !use32 {
		if cap(mag64) < n {
			mag64 = make([]uint64, n)
		} else {
			mag64 = mag64[:n]
		}
	}
	*buffer = codeBlock{width: width, height: height, orientation: orientation, style: style, precision: 62, use32: use32,
		mag32: mag32, magnitude: mag64, state: buffer.state, flags: flags, lowest: lowest, neighbors: neighbors}
	return buffer, nil
}

// newBlockBuffer 分配已纳入重建预算的码块32位幅度和状态缓冲
// 入参: samples 最大码块样本数
// 返回: *codeBlock 空白工作缓冲
func newBlockBuffer(samples int) *codeBlock {
	state := make([]uint8, 3*samples)
	return &codeBlock{mag32: make([]uint32, samples), state: state, flags: state[:samples:samples],
		lowest: state[samples : 2*samples : 2*samples], neighbors: state[2*samples:]}
}

// encodePreparedBlock 在已填充样本的复用码块上执行T1编码并按需增量计算率失真点
// 入参: ctx 上下文, b 已加载幅度与标志的码块, planes 有效位平面数, initBase 背景初始失真, initROI ROI未缩放初始失真, needRates 是否计算逐遍截断点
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
				if kind == 0 || pass == first {
					if err := ctx.Err(); err != nil {
						return encodedBlock{}, nil, err
					}
				}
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
				if kind == 0 || pass == first {
					if err := ctx.Err(); err != nil {
						return encodedBlock{}, nil, err
					}
				}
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
// 入参: ctx 上下文, encoded 码块数据, shift ROI移位量, precision 量化幅度位数, width 宽度, height 高度, orientation 子带方向, style 编码方式, limits 当前码块资源限制, buffer 已单独计入预算的复用缓冲，可为nil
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
	if err := b.decode(ctx, encoded); err != nil {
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

// makeSignContextTable 预计算T.800表D.2和D.3的符号上下文与预测位查找表
// 返回: [25]uint8 查找表，低4位为上下文索引，第4位为符号预测位
func makeSignContextTable() [25]uint8 {
	var table [25]uint8
	for h := -2; h <= 2; h++ {
		for v := -2; v <= 2; v++ {
			hc, vc := max(-1, min(1, h)), max(-1, min(1, v))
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
			table[(h+2)*5+v+2] = uint8(cx) | xor<<4
		}
	}
	return table
}

// decode 逐遍解码码块，按编码段分离标准MQ路径与旁路路径
// 入参: ctx 上下文, encoded 码块数据
// 返回: error 错误信息
func (b *codeBlock) decode(ctx context.Context, encoded encodedBlock) error {
	total, first := max(0, 3*encoded.bitPlanes-2), 0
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
				if kind == 0 || pass == first {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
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
			if kind == 0 || pass == first {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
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
	return ctx.Err()
}

// decodeSPPMQ 执行标准MQ解码端显著性传播遍，将MQ区间寄存器化并跳过无邻接空列
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSPPMQ(plane int, mq *mqDecoder) {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	ctxTable := &blockContexts[b.orientation]
	a, c := mq.a, mq.c
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasNbr == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&blockSignificant != 0 {
					continue
				}
				mask := neighbors[i]
				if mask == 0 {
					continue
				}
				flags[i] = flag | blockVisited
				cx := int(ctxTable[mask])
				st := mq.states[cx]
				t := &mqTransitions[st]
				na := a - t.qe
				var bit uint8
				if na >= 0x8000 && c >= t.qe16 {
					a = na
					c -= t.qe16
					bit = st & 1
				} else {
					bit, a, c = mq.decodeSlowReg(cx, st, t, na, c)
				}
				if bit != 0 {
					mq.a, mq.c = a, c
					b.decodeSignMQ(x, y, plane, mq)
					a, c = mq.a, mq.c
				}
			}
		}
	}
	mq.a, mq.c = a, c
}

// decodeSPPRaw 执行旁路解码端显著性传播遍
// 入参: plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeSPPRaw(plane int, raw *rawBits) error {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasNbr == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&blockSignificant != 0 {
					continue
				}
				if neighbors[i] == 0 {
					continue
				}
				flags[i] = flag | blockVisited
				bit, err := raw.bit()
				if err != nil {
					return err
				}
				if bit != 0 {
					if err := b.decodeSignRaw(x, y, plane, raw); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

// decodeMRPMQ 执行标准MQ解码端幅度细化遍，外提无ROI快速路径并将MQ区间寄存器化
// 入参: plane 位平面, mq MQ解码器
func (b *codeBlock) decodeMRPMQ(plane int, mq *mqDecoder) {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	a, c := mq.a, mq.c
	if b.roi == 0 && b.use32 && plane < int(b.precision) {
		mag32, lowest := b.mag32, b.lowest
		bitMask := uint32(1) << plane
		low := uint8(plane)
		for stripe := 0; stripe < h; stripe += 4 {
			row0 := stripe * w
			end := min(stripe+4, h)
			for x := 0; x < w; x++ {
				head := row0 + x
				if flags[head]&blockColHasSig == 0 {
					continue
				}
				for y, i := stripe, head; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != blockSignificant {
						continue
					}
					cx := 14
					if flag&blockRefined != 0 {
						cx = 16
					} else if neighbors[i] != 0 {
						cx = 15
					}
					st := mq.states[cx]
					t := &mqTransitions[st]
					na := a - t.qe
					var bit uint8
					if na >= 0x8000 && c >= t.qe16 {
						a = na
						c -= t.qe16
						bit = st & 1
					} else {
						bit, a, c = mq.decodeSlowReg(cx, st, t, na, c)
					}
					if bit != 0 {
						mag32[i] |= bitMask
					}
					lowest[i] = low
					flags[i] = flag | blockRefined
				}
			}
		}
		mq.a, mq.c = a, c
		return
	}
	if b.roi == 0 && !b.use32 && plane < int(b.precision) {
		mag64, lowest := b.magnitude, b.lowest
		bitMask := uint64(1) << plane
		low := uint8(plane)
		for stripe := 0; stripe < h; stripe += 4 {
			row0 := stripe * w
			end := min(stripe+4, h)
			for x := 0; x < w; x++ {
				head := row0 + x
				if flags[head]&blockColHasSig == 0 {
					continue
				}
				for y, i := stripe, head; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != blockSignificant {
						continue
					}
					cx := 14
					if flag&blockRefined != 0 {
						cx = 16
					} else if neighbors[i] != 0 {
						cx = 15
					}
					st := mq.states[cx]
					t := &mqTransitions[st]
					na := a - t.qe
					var bit uint8
					if na >= 0x8000 && c >= t.qe16 {
						a = na
						c -= t.qe16
						bit = st & 1
					} else {
						bit, a, c = mq.decodeSlowReg(cx, st, t, na, c)
					}
					if bit != 0 {
						mag64[i] |= bitMask
					}
					lowest[i] = low
					flags[i] = flag | blockRefined
				}
			}
		}
		mq.a, mq.c = a, c
		return
	}
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasSig == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&(blockSignificant|blockVisited) != blockSignificant {
					continue
				}
				cx := 14
				if flag&blockRefined != 0 {
					cx = 16
				} else if neighbors[i] != 0 {
					cx = 15
				}
				st := mq.states[cx]
				t := &mqTransitions[st]
				na := a - t.qe
				var bit uint8
				if na >= 0x8000 && c >= t.qe16 {
					a = na
					c -= t.qe16
					bit = st & 1
				} else {
					bit, a, c = mq.decodeSlowReg(cx, st, t, na, c)
				}
				b.decodeStoreMagnitudeBit(i, plane, bit)
				flags[i] = flag | blockRefined
			}
		}
	}
	mq.a, mq.c = a, c
}

// decodeMRPRaw 执行旁路解码端幅度细化遍，外提无ROI快速路径
// 入参: plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeMRPRaw(plane int, raw *rawBits) error {
	w, h := b.width, b.height
	flags := b.flags
	if b.roi == 0 && b.use32 && plane < int(b.precision) {
		mag32, lowest := b.mag32, b.lowest
		bit := uint32(1) << plane
		low := uint8(plane)
		for stripe := 0; stripe < h; stripe += 4 {
			row0 := stripe * w
			end := min(stripe+4, h)
			for x := 0; x < w; x++ {
				head := row0 + x
				if flags[head]&blockColHasSig == 0 {
					continue
				}
				for y, i := stripe, head; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != blockSignificant {
						continue
					}
					value, err := raw.bit()
					if err != nil {
						return err
					}
					if value != 0 {
						mag32[i] |= bit
					}
					lowest[i] = low
					flags[i] = flag | blockRefined
				}
			}
		}
		return nil
	}
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasSig == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&(blockSignificant|blockVisited) != blockSignificant {
					continue
				}
				value, err := raw.bit()
				if err != nil {
					return err
				}
				b.decodeStoreMagnitudeBit(i, plane, value)
				flags[i] = flag | blockRefined
			}
		}
	}
	return nil
}

// decodeCUPMQ 执行解码端清理遍，首有效位平面跳过遍历标志清理并将MQ区间寄存器化
// 入参: plane 位平面, mq MQ解码器, clearVisited 是否清除遍历标志
// 返回: error 错误信息
func (b *codeBlock) decodeCUPMQ(plane int, mq *mqDecoder, clearVisited bool) error {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	ctxTable := &blockContexts[b.orientation]
	a, c := mq.a, mq.c
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		if end-stripe == 4 {
			for x := 0; x < w; x++ {
				head := row0 + x
				y0 := stripe
				if flags[head]&(blockColHasNbr|blockColHasSig) == 0 {
					st := mq.states[17]
					t := &mqTransitions[st]
					na := a - t.qe
					var agg uint8
					if na >= 0x8000 && c >= t.qe16 {
						a = na
						c -= t.qe16
						agg = st & 1
					} else {
						agg, a, c = mq.decodeSlowReg(17, st, t, na, c)
					}
					if agg == 0 {
						continue
					}
					mq.a, mq.c = a, c
					hi := mq.decode(18)
					lo := mq.decode(18)
					y0 = stripe + int(hi<<1|lo)
					b.decodeSignMQ(x, y0, plane, mq)
					a, c = mq.a, mq.c
					y0++
				}
				for y, i := y0, y0*w+x; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != 0 {
						if clearVisited && flag&blockVisited != 0 {
							flags[i] = flag &^ blockVisited
						}
						continue
					}
					cx := int(ctxTable[neighbors[i]])
					st := mq.states[cx]
					t := &mqTransitions[st]
					na := a - t.qe
					var bit uint8
					if na >= 0x8000 && c >= t.qe16 {
						a = na
						c -= t.qe16
						bit = st & 1
					} else {
						bit, a, c = mq.decodeSlowReg(cx, st, t, na, c)
					}
					if bit != 0 {
						mq.a, mq.c = a, c
						b.decodeSignMQ(x, y, plane, mq)
						a, c = mq.a, mq.c
					}
				}
			}
			continue
		}
		for x := 0; x < w; x++ {
			for y, i := stripe, row0+x; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&(blockSignificant|blockVisited) != 0 {
					if clearVisited && flag&blockVisited != 0 {
						flags[i] = flag &^ blockVisited
					}
					continue
				}
				cx := int(ctxTable[neighbors[i]])
				st := mq.states[cx]
				t := &mqTransitions[st]
				na := a - t.qe
				var bit uint8
				if na >= 0x8000 && c >= t.qe16 {
					a = na
					c -= t.qe16
					bit = st & 1
				} else {
					bit, a, c = mq.decodeSlowReg(cx, st, t, na, c)
				}
				if bit != 0 {
					mq.a, mq.c = a, c
					b.decodeSignMQ(x, y, plane, mq)
					a, c = mq.a, mq.c
				}
			}
		}
	}
	mq.a, mq.c = a, c
	if b.style&CodeBlockSegmentation != 0 {
		var symbol uint8
		for range 4 {
			symbol = symbol<<1 | mq.decode(18)
		}
		if symbol != 10 {
			return FormatError("code-block segmentation symbol")
		}
	}
	return nil
}

// encodeSPPMQ 执行标准MQ编码端显著性传播遍并按需累计失真变化量，将MQ区间寄存器化
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeSPPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	ctxTable := &blockContexts[b.orientation]
	var dBase, dROI float64
	a, c := mq.a, mq.c
	fast32 := b.roi == 0 && b.use32
	mag32 := b.mag32
	shift := uint(plane)
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasNbr == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&blockSignificant != 0 {
					continue
				}
				mask := neighbors[i]
				if mask == 0 {
					continue
				}
				flags[i] = flag | blockVisited
				var value uint8
				if fast32 {
					value = uint8(mag32[i] >> shift & 1)
				} else {
					value = b.magnitudeBit(i, plane)
				}
				cx := int(ctxTable[mask])
				st := mq.states[cx]
				t := &mqTransitions[st]
				na := a - t.qe
				if value == st&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					a, c = mq.encodeSlowReg(cx, value, st, t, na, c)
				}
				if value != 0 {
					mq.a, mq.c = a, c
					b.encodeSignMQ(x, y, plane, mq, needRates, &dBase, &dROI)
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
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	var dBase, dROI float64
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasNbr == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&blockSignificant != 0 {
					continue
				}
				if neighbors[i] == 0 {
					continue
				}
				flags[i] = flag | blockVisited
				value := b.magnitudeBit(i, plane)
				writer.bit(value)
				if value != 0 {
					b.encodeSignRaw(x, y, plane, writer, needRates, &dBase, &dROI)
				}
			}
		}
	}
	return dBase, dROI
}

// encodeMRPMQ 执行标准MQ编码端幅度细化遍并按需累计失真变化量，将MQ区间寄存器化
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeMRPMQ(plane int, mq *mqEncoder, needRates bool) (float64, float64) {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	var dBase, dROI float64
	a, c := mq.a, mq.c
	if b.roi == 0 && b.use32 && !needRates {
		mag32 := b.mag32
		shift := uint(plane)
		for stripe := 0; stripe < h; stripe += 4 {
			row0 := stripe * w
			end := min(stripe+4, h)
			for x := 0; x < w; x++ {
				head := row0 + x
				if flags[head]&blockColHasSig == 0 {
					continue
				}
				for y, i := stripe, head; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != blockSignificant {
						continue
					}
					cx := 14
					if flag&blockRefined != 0 {
						cx = 16
					} else if neighbors[i] != 0 {
						cx = 15
					}
					value := uint8(mag32[i] >> shift & 1)
					st := mq.states[cx]
					t := &mqTransitions[st]
					na := a - t.qe
					if value == st&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						a, c = mq.encodeSlowReg(cx, value, st, t, na, c)
					}
					flags[i] = flag | blockRefined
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
		for stripe := 0; stripe < h; stripe += 4 {
			row0 := stripe * w
			end := min(stripe+4, h)
			for x := 0; x < w; x++ {
				head := row0 + x
				if flags[head]&blockColHasSig == 0 {
					continue
				}
				for y, i := stripe, head; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != blockSignificant {
						continue
					}
					cx := 14
					if flag&blockRefined != 0 {
						cx = 16
					} else if neighbors[i] != 0 {
						cx = 15
					}
					mag := mag32[i]
					value := uint8(mag >> shift & 1)
					st := mq.states[cx]
					t := &mqTransitions[st]
					na := a - t.qe
					if value == st&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						a, c = mq.encodeSlowReg(cx, value, st, t, na, c)
					}
					r := float64(mag & lowMask)
					eOld := r
					if value == 0 {
						eOld -= stepF
					}
					eNew := r - halfF
					dBase += (eNew - eOld) * (eNew + eOld)
					flags[i] = flag | blockRefined
				}
			}
		}
		mq.a, mq.c = a, c
		return dBase, 0
	}
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasSig == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&(blockSignificant|blockVisited) != blockSignificant {
					continue
				}
				cx := 14
				if flag&blockRefined != 0 {
					cx = 16
				} else if neighbors[i] != 0 {
					cx = 15
				}
				value := b.magnitudeBit(i, plane)
				st := mq.states[cx]
				t := &mqTransitions[st]
				na := a - t.qe
				if value == st&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					a, c = mq.encodeSlowReg(cx, value, st, t, na, c)
				}
				if needRates {
					b.addRefineDelta(i, plane, value, &dBase, &dROI)
				}
				flags[i] = flag | blockRefined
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
	w, h := b.width, b.height
	flags := b.flags
	var dBase, dROI float64
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		for x := 0; x < w; x++ {
			head := row0 + x
			if flags[head]&blockColHasSig == 0 {
				continue
			}
			for y, i := stripe, head; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&(blockSignificant|blockVisited) != blockSignificant {
					continue
				}
				value := b.magnitudeBit(i, plane)
				writer.bit(value)
				if needRates {
					b.addRefineDelta(i, plane, value, &dBase, &dROI)
				}
				flags[i] = flag | blockRefined
			}
		}
	}
	return dBase, dROI
}

// encodeCUPMQ 执行编码端清理遍并按需累计失真变化量，将MQ区间寄存器化
// 入参: plane 位平面, mq MQ编码器, needRates 是否累计失真变化量, clearVisited 是否清除遍历标志
// 返回: float64 非ROI失真变化量, float64 ROI未缩放失真变化量
func (b *codeBlock) encodeCUPMQ(plane int, mq *mqEncoder, needRates, clearVisited bool) (float64, float64) {
	w, h := b.width, b.height
	flags, neighbors := b.flags, b.neighbors
	ctxTable := &blockContexts[b.orientation]
	var dBase, dROI float64
	a, c := mq.a, mq.c
	fast32 := b.roi == 0 && b.use32
	mag32 := b.mag32
	shift := uint(plane)
	bitMask32 := uint32(1) << shift
	for stripe := 0; stripe < h; stripe += 4 {
		row0 := stripe * w
		end := min(stripe+4, h)
		if end-stripe == 4 {
			for x := 0; x < w; x++ {
				head := row0 + x
				y0 := stripe
				if flags[head]&(blockColHasNbr|blockColHasSig) == 0 {
					run := 0
					if fast32 {
						if mag32[head]&bitMask32 == 0 {
							run = 1
							if mag32[head+w]&bitMask32 == 0 {
								run = 2
								if mag32[head+2*w]&bitMask32 == 0 {
									run = 3
									if mag32[head+3*w]&bitMask32 == 0 {
										run = 4
									}
								}
							}
						}
					} else {
						for run < 4 && b.magnitudeBit(head+run*w, plane) == 0 {
							run++
						}
					}
					if run == 4 {
						st := mq.states[17]
						t := &mqTransitions[st]
						na := a - t.qe
						if st&1 == 0 && na >= 0x8000 {
							a = na
							c += t.qe
						} else {
							a, c = mq.encodeSlowReg(17, 0, st, t, na, c)
						}
						continue
					}
					mq.a, mq.c = a, c
					mq.encode(17, 1)
					mq.encode(18, uint8(run>>1))
					mq.encode(18, uint8(run&1))
					y0 = stripe + run
					b.encodeSignMQ(x, y0, plane, mq, needRates, &dBase, &dROI)
					a, c = mq.a, mq.c
					y0++
				}
				for y, i := y0, y0*w+x; y < end; y, i = y+1, i+w {
					flag := flags[i]
					if flag&(blockSignificant|blockVisited) != 0 {
						if clearVisited && flag&blockVisited != 0 {
							flags[i] = flag &^ blockVisited
						}
						continue
					}
					var value uint8
					if fast32 {
						value = uint8(mag32[i] >> shift & 1)
					} else {
						value = b.magnitudeBit(i, plane)
					}
					cx := int(ctxTable[neighbors[i]])
					st := mq.states[cx]
					t := &mqTransitions[st]
					na := a - t.qe
					if value == st&1 && na >= 0x8000 {
						a = na
						c += t.qe
					} else {
						a, c = mq.encodeSlowReg(cx, value, st, t, na, c)
					}
					if value != 0 {
						mq.a, mq.c = a, c
						b.encodeSignMQ(x, y, plane, mq, needRates, &dBase, &dROI)
						a, c = mq.a, mq.c
					}
				}
			}
			continue
		}
		for x := 0; x < w; x++ {
			for y, i := stripe, row0+x; y < end; y, i = y+1, i+w {
				flag := flags[i]
				if flag&(blockSignificant|blockVisited) != 0 {
					if clearVisited && flag&blockVisited != 0 {
						flags[i] = flag &^ blockVisited
					}
					continue
				}
				var value uint8
				if fast32 {
					value = uint8(mag32[i] >> shift & 1)
				} else {
					value = b.magnitudeBit(i, plane)
				}
				cx := int(ctxTable[neighbors[i]])
				st := mq.states[cx]
				t := &mqTransitions[st]
				na := a - t.qe
				if value == st&1 && na >= 0x8000 {
					a = na
					c += t.qe
				} else {
					a, c = mq.encodeSlowReg(cx, value, st, t, na, c)
				}
				if value != 0 {
					mq.a, mq.c = a, c
					b.encodeSignMQ(x, y, plane, mq, needRates, &dBase, &dROI)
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

// decodeSignMQ 在系数首次显著时通过MQ解码符号并初始化幅度与邻接状态
// 入参: x 横坐标, y 纵坐标, plane 位平面, mq MQ解码器
func (b *codeBlock) decodeSignMQ(x, y, plane int, mq *mqDecoder) {
	w := b.width
	i := y*w + x
	cx, xor := b.signContext(x, y)
	negative := mq.decode(cx) ^ xor
	flag := (b.flags[i] &^ blockNegative) | blockSignificant
	if negative != 0 {
		flag |= blockNegative
	}
	if b.roi != 0 && plane >= int(b.roi) {
		flag |= blockROI
	}
	b.flags[i] = flag
	b.flags[(y&^3)*w+x] |= blockColHasSig
	b.hasSig = true
	b.rowSig[y>>6] |= uint64(1) << (uint(y) & 63)
	b.decodeInitMagnitudeBit(i, plane)
	b.markNeighbors(x, y)
}

// decodeSignRaw 在系数首次显著时从旁路位流解码符号并初始化幅度与邻接状态
// 入参: x 横坐标, y 纵坐标, plane 位平面, raw 旁路位流
// 返回: error 错误信息
func (b *codeBlock) decodeSignRaw(x, y, plane int, raw *rawBits) error {
	negative, err := raw.bit()
	if err != nil {
		return err
	}
	w := b.width
	i := y*w + x
	flag := (b.flags[i] &^ blockNegative) | blockSignificant
	if negative != 0 {
		flag |= blockNegative
	}
	if b.roi != 0 && plane >= int(b.roi) {
		flag |= blockROI
	}
	b.flags[i] = flag
	b.flags[(y&^3)*w+x] |= blockColHasSig
	b.hasSig = true
	b.rowSig[y>>6] |= uint64(1) << (uint(y) & 63)
	b.decodeInitMagnitudeBit(i, plane)
	b.markNeighbors(x, y)
	return nil
}

// encodeSignMQ 在系数首次显著时通过MQ编码符号并按需累计失真变化量
// 入参: x 横坐标, y 纵坐标, plane 位平面, mq MQ编码器, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) encodeSignMQ(x, y, plane int, mq *mqEncoder, needRates bool, dBase, dROI *float64) {
	w := b.width
	i := y*w + x
	cx, xor := b.signContext(x, y)
	negative := uint8(0)
	if b.flags[i]&blockNegative != 0 {
		negative = 1
	}
	mq.encode(cx, negative^xor)
	b.flags[i] |= blockSignificant
	b.flags[(y&^3)*w+x] |= blockColHasSig
	if needRates {
		b.addSignDelta(i, plane, dBase, dROI)
	}
	b.markNeighbors(x, y)
}

// encodeSignRaw 在系数首次显著时向旁路位流编码符号并按需累计失真变化量
// 入参: x 横坐标, y 纵坐标, plane 位平面, writer 旁路位流写入器, needRates 是否累计失真, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) encodeSignRaw(x, y, plane int, writer *packetWriter, needRates bool, dBase, dROI *float64) {
	w := b.width
	i := y*w + x
	negative := uint8(0)
	if b.flags[i]&blockNegative != 0 {
		negative = 1
	}
	writer.bit(negative)
	b.flags[i] |= blockSignificant
	b.flags[(y&^3)*w+x] |= blockColHasSig
	if needRates {
		b.addSignDelta(i, plane, dBase, dROI)
	}
	b.markNeighbors(x, y)
}

// magnitudeValue 按当前缓冲位宽读取系数幅度
// 入参: index 系数索引
// 返回: uint64 系数幅度
func (b *codeBlock) magnitudeValue(index int) uint64 {
	if b.use32 {
		return uint64(b.mag32[index])
	}
	return b.magnitude[index]
}

// addSignDelta 累加样本首次显著带来的重建失真变化量
// 入参: index 系数索引, plane 码流位平面, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) addSignDelta(index, plane int, dBase, dROI *float64) {
	isROI := b.flags[index]&blockROI != 0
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
// 入参: index 系数索引, plane 码流位平面, value 细化位值, dBase 非ROI失真累计地址, dROI ROI失真累计地址
func (b *codeBlock) addRefineDelta(index, plane int, value uint8, dBase, dROI *float64) {
	isROI := b.flags[index]&blockROI != 0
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
// 入参: index 系数索引, plane 码流位平面
// 返回: uint8 位值
func (b *codeBlock) magnitudeBit(index, plane int) uint8 {
	if b.flags[index]&blockROI != 0 {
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
// 入参: index 系数索引, plane 码流位平面
func (b *codeBlock) decodeInitMagnitudeBit(index, plane int) {
	if b.roi != 0 && b.flags[index]&blockROI != 0 {
		plane -= int(b.roi)
	}
	if plane >= int(b.precision) {
		if b.use32 {
			b.mag32[index] = 0
		} else {
			b.magnitude[index] = 0
		}
		b.lowest[index] = b.precision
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
	b.lowest[index] = uint8(max(0, plane))
}

// decodeStoreMagnitudeBit 根据ROI移位量还原系数位，更新幅度和已解码精度
// 入参: index 系数索引, plane 码流位平面, value 位值
func (b *codeBlock) decodeStoreMagnitudeBit(index, plane int, value uint8) {
	if b.flags[index]&blockROI != 0 {
		plane -= int(b.roi)
	}
	if plane >= int(b.precision) {
		b.lowest[index] = b.precision
		return
	}
	if plane >= 0 {
		if b.use32 {
			b.mag32[index] |= uint32(value) << plane
		} else {
			b.magnitude[index] |= uint64(value) << plane
		}
	}
	b.lowest[index] = uint8(max(0, plane))
}

// markNeighbors 更新新显著系数的邻接状态与4像素列聚合标志
// 入参: x 横坐标, y 纵坐标
func (b *codeBlock) markNeighbors(x, y int) {
	w, h := b.width, b.height
	i := y*w + x
	head := (y&^3)*w + x
	neighbors, flags := b.neighbors, b.flags
	if x > 0 {
		neighbors[i-1] |= 2
		flags[head-1] |= blockColHasNbr
	}
	if x+1 < w {
		neighbors[i+1] |= 1
		flags[head+1] |= blockColHasNbr
	}
	if y > 0 && (b.style&CodeBlockCausal == 0 || y&3 != 0) {
		up := i - w
		upHead := head
		if y&3 == 0 {
			upHead -= 4 * w
		}
		neighbors[up] |= 8
		flags[upHead] |= blockColHasNbr
		if x > 0 {
			neighbors[up-1] |= 128
			flags[upHead-1] |= blockColHasNbr
		}
		if x+1 < w {
			neighbors[up+1] |= 64
			flags[upHead+1] |= blockColHasNbr
		}
	}
	if y+1 < h {
		down := i + w
		downHead := head
		if y&3 == 3 {
			downHead += 4 * w
		}
		neighbors[down] |= 4
		flags[downHead] |= blockColHasNbr
		if x > 0 {
			neighbors[down-1] |= 32
			flags[downHead-1] |= blockColHasNbr
		}
		if x+1 < w {
			neighbors[down+1] |= 16
			flags[downHead+1] |= blockColHasNbr
		}
	}
}

// signContext 依据T.800表D.2和D.3通过查表快速选择符号上下文及预测位
// 入参: x 横坐标, y 纵坐标
// 返回: int 上下文索引, uint8 符号预测位
func (b *codeBlock) signContext(x, y int) (int, uint8) {
	w, h := b.width, b.height
	flags := b.flags
	i := y*w + x
	var hc, vc int
	if x > 0 {
		hc += int(signContribTable[flags[i-1]&3])
	}
	if x+1 < w {
		hc += int(signContribTable[flags[i+1]&3])
	}
	if y > 0 {
		vc += int(signContribTable[flags[i-w]&3])
	}
	if y+1 < h && (b.style&CodeBlockCausal == 0 || y&3 != 3) {
		vc += int(signContribTable[flags[i+w]&3])
	}
	entry := signContextTable[(hc+2)*5+vc+2]
	return int(entry & 15), entry >> 4
}

// coefficient 返回有符号系数，可使用未解码区间的中点重建
// 入参: index 系数索引, midpoint 是否使用中点
// 返回: int64 系数
func (b *codeBlock) coefficient(index int, midpoint bool) int64 {
	flag := b.flags[index]
	if flag&blockSignificant == 0 {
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
	if midpoint && b.lowest[index] > 0 {
		v |= uint64(1) << (b.lowest[index] - 1)
	}
	if flag&blockNegative != 0 {
		return -int64(v)
	}
	return int64(v)
}
