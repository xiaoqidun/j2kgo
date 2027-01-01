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
	"encoding/binary"
	"io"
	"math/bits"
)

// mqUniformQe与mqDefaultAShifted等为MQ算术编解码的核心对齐常量
const (
	mqUniformQe        uint32 = 0x5601
	mqDefaultAShifted  uint32 = 0x8000 << 16
	mqUniformQeShifted uint32 = 0x5601 << 16
)

// mqEmptyData 空码段使用的虚拟填充字节
var mqEmptyData = [2]byte{255, 255}

// mqProbabilities T.800表C.2规定的47组概率与状态转移
var mqProbabilities = [...]mqProbability{
	{0x5601, 1, 1, true}, {0x3401, 2, 6, false}, {0x1801, 3, 9, false}, {0x0ac1, 4, 12, false},
	{0x0521, 5, 29, false}, {0x0221, 38, 33, false}, {0x5601, 7, 6, true}, {0x5401, 8, 14, false},
	{0x4801, 9, 14, false}, {0x3801, 10, 14, false}, {0x3001, 11, 17, false}, {0x2401, 12, 18, false},
	{0x1c01, 13, 20, false}, {0x1601, 29, 21, false}, {0x5601, 15, 14, true}, {0x5401, 16, 14, false},
	{0x5101, 17, 15, false}, {0x4801, 18, 16, false}, {0x3801, 19, 17, false}, {0x3401, 20, 18, false},
	{0x3001, 21, 19, false}, {0x2801, 22, 19, false}, {0x2401, 23, 20, false}, {0x2201, 24, 21, false},
	{0x1c01, 25, 22, false}, {0x1801, 26, 23, false}, {0x1601, 27, 24, false}, {0x1401, 28, 25, false},
	{0x1201, 29, 26, false}, {0x1101, 30, 27, false}, {0x0ac1, 31, 28, false}, {0x09c1, 32, 29, false},
	{0x08a1, 33, 30, false}, {0x0521, 34, 31, false}, {0x0441, 35, 32, false}, {0x02a1, 36, 33, false},
	{0x0221, 37, 34, false}, {0x0141, 38, 35, false}, {0x0111, 39, 36, false}, {0x0085, 40, 37, false},
	{0x0049, 41, 38, false}, {0x0025, 42, 39, false}, {0x0015, 43, 40, false}, {0x0009, 44, 41, false},
	{0x0005, 45, 42, false}, {0x0001, 45, 43, false}, {0x5601, 46, 46, false},
}

// mqPackedStates 按合并状态预计算的64位打包解码状态表
var mqPackedStates = makeMQPackedStates()

// mqEncPackedStates 按合并状态预计算的64位打包编码状态表
var mqEncPackedStates = makeMQEncPackedStates()

// mqQeInv 47项概率估计值的定点倒数表，用于无除法计算floor(diff/qe)
var mqQeInv = makeMQQeInv()

// mqInitDecStates 码块19个上下文的初始64位打包解码状态
var mqInitDecStates = makeInitialMQDecStates()

// mqInitEncStates 码块19个上下文的初始64位打包编码状态
var mqInitEncStates = makeInitialMQEncStates()

// mqProbability T.800表C.2的概率估计状态
type mqProbability struct {
	qe        uint32
	mps       uint8
	lps       uint8
	switchMPS bool
}

// mqEncoder MQ算术编码寄存器及64位打包上下文
type mqEncoder struct {
	a, c    uint32
	ct      uint8
	ctInit  uint8
	bitsOut int
	states  [19]uint64
	data    []byte
}

// mqDecoder MQ算术解码寄存器及上下文
type mqDecoder struct {
	c        uint64
	a        uint32
	ct       uint32
	cLimit   uint32
	states   [19]uint64
	data     []byte
	position int
	b        byte
	stdMode  bool
}

// rawBits 读取算术编码旁路位流，允许码段末尾虚拟0xFF填充
type rawBits struct {
	data      []byte
	position  int
	current   byte
	remaining uint8
}

// makeMQPackedStates 预计算64位打包MQ解码状态表，单次访存提供Qe、移位量、MPS与后继状态
// 返回: [256]uint64 打包解码状态表
func makeMQPackedStates() [256]uint64 {
	var table [256]uint64
	for i, p := range mqProbabilities {
		qShift := uint64(16 - bits.Len32(p.qe))
		for mps := uint8(0); mps < 2; mps++ {
			cur := uint8(i)<<1 | mps
			nmps := p.mps<<1 | mps
			nlps := p.lps<<1 | mps
			if p.switchMPS {
				nlps ^= 1
			}
			table[cur] = uint64(p.qe)<<48 | qShift<<24 | uint64(nlps)<<16 | uint64(nmps)<<8 | uint64(cur)
		}
	}
	return table
}

// makeMQEncPackedStates 预计算64位打包MQ编码状态表，单次访存提供Qe、移位量、MPS、概率索引与后继状态
// 返回: [256]uint64 打包编码状态表
func makeMQEncPackedStates() [256]uint64 {
	return makeMQPackedStates()
}

// makeMQQeInv 预计算47项概率估计值的Q31向上取整倒数，覆盖diff∈[0,32767]且逐位等价于硬件除法
// 返回: [47]uint32 定点倒数表
func makeMQQeInv() [47]uint32 {
	var table [47]uint32
	for i, p := range mqProbabilities {
		table[i] = uint32(((uint64(1) << 31) + uint64(p.qe) - 1) / uint64(p.qe))
	}
	return table
}

// makeInitialMQDecStates 预计算码块19个上下文的初始64位打包解码状态
// 返回: [19]uint64 初始打包解码状态
func makeInitialMQDecStates() [19]uint64 {
	s0 := mqPackedStates[0]
	var states [19]uint64
	for i := range states {
		states[i] = s0
	}
	states[0] = mqPackedStates[4<<1]
	states[17] = mqPackedStates[3<<1]
	states[18] = mqPackedStates[46<<1]
	return states
}

// makeInitialMQEncStates 预计算码块19个上下文的初始64位打包编码状态
// 返回: [19]uint64 初始打包编码状态
func makeInitialMQEncStates() [19]uint64 {
	s0 := mqEncPackedStates[0]
	var states [19]uint64
	for i := range states {
		states[i] = s0
	}
	states[0] = mqEncPackedStates[4<<1]
	states[17] = mqEncPackedStates[3<<1]
	states[18] = mqEncPackedStates[46<<1]
	return states
}

// newMQEncoder 初始化MQ编码器
// 返回: mqEncoder 算术编码器
func newMQEncoder() mqEncoder {
	buf := make([]byte, 1, 256)
	return mqEncoder{a: 0x8000, ct: 12, ctInit: 12, states: mqInitEncStates, data: buf}
}

// newMQEncoderWithBuf 复用预分配字节缓冲初始化MQ编码器，消除倍增扩容开销
// 入参: buf 可复用字节缓冲
// 返回: mqEncoder 算术编码器
func newMQEncoderWithBuf(buf []byte) mqEncoder {
	if cap(buf) < 4096 {
		buf = make([]byte, 1, 4096)
	} else {
		buf = buf[:1]
		buf[0] = 0
	}
	return mqEncoder{a: 0x8000, ct: 12, ctInit: 12, states: mqInitEncStates, data: buf}
}

// newMQDecoder 初始化只读反相c与单比较cLimit架构MQ解码器，不覆盖输入末尾字节
// 入参: data 编码数据
// 返回: mqDecoder 算术解码器, error 错误信息
func newMQDecoder(data []byte) (mqDecoder, error) {
	if len(data) == 0 {
		return mqDecoder{}, io.ErrUnexpectedEOF
	}
	b0 := data[0]
	d := mqDecoder{
		c:      uint64(b0^0xff) << 48,
		a:      mqDefaultAShifted,
		states: mqInitDecStates,
		data:   data,
		b:      b0,
	}
	if b0 == 0xff {
		b1 := byte(0xff)
		if len(data) > 1 {
			b1 = data[1]
		}
		if b1 > 0x8f {
			d.ct = 8
		} else if b1 <= 0x7f {
			d.position = 1
			d.b = b1
			d.c += uint64(0x7f-b1) << 41
			d.ct = 7
		} else {
			d.position = 1
			d.b = b1
			d.c = ((uint64(0xff) << 48) + (uint64(b1) << 41)) << 7
			d.ct = 0
			d.stdMode = true
			d.cLimit = ^uint32(0)
			return d, nil
		}
	} else {
		d.position = 1
		if len(data) > 1 {
			d.b = data[1]
		} else {
			d.b = 0xff
		}
		d.c += uint64(d.b^0xff) << 40
		d.ct = 8
	}
	d.c <<= 7
	d.ct -= 7
	if d.b != 0xff && d.position+4 < len(data) {
		inv := ^binary.BigEndian.Uint32(data[d.position+1:])
		if (inv-0x01010101)&^inv&0x80808080 == 0 {
			d.c |= uint64(inv) << (16 - d.ct)
			d.position += 4
			d.b = 0
			d.ct += 32
		}
	}
	d.cLimit = max(uint32(d.c>>32), mqDefaultAShifted-1)
	return d, nil
}

// encode 在指定上下文中编码一个二值符号，使用64位打包状态前置无归一化MPS快速路径
// 入参: context 上下文索引, value 二值符号
func (e *mqEncoder) encode(context int, value uint8) {
	st := e.states[context]
	qe := uint32(st >> 48)
	a := e.a - qe
	if value == uint8(st&1) && a >= 0x8000 {
		e.a = a
		e.c += qe
		return
	}
	e.a, e.c = e.encodeSlowReg(context, value, st, a, e.c)
}

// encodeSlowReg 通过寄存器参数和返回值处理状态转移与批量归一化，减少内存写回
// 入参: context 上下文索引, value 二值符号, st 当前64位打包状态, a 扣除Qe后的区间长度, c 当前码寄存器
// 返回: uint32 更新后的区间长度, uint32 更新后的码寄存器
func (e *mqEncoder) encodeSlowReg(context int, value uint8, st uint64, a, c uint32) (uint32, uint32) {
	nextSt, na, nc, nct := e.encodeSlowStateReg(value, st, a, c, uint32(e.ct))
	e.states[context] = nextSt
	e.ct = uint8(nct)
	return na, nc
}

// encodeSlowStateReg 无上下文访存处理MQ编码慢路径状态转移与批量归一化，返回更新后的64位打包状态与寄存器
// 入参: value 二值符号, st 当前64位打包状态, a 扣除Qe后的区间长度, c 当前码寄存器, ct 剩余有效位数
// 返回: uint64 更新后的64位打包状态, uint32 更新后的区间长度, uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (e *mqEncoder) encodeSlowStateReg(value uint8, st uint64, a, c, ct uint32) (uint64, uint32, uint32, uint32) {
	qe := uint32(st >> 48)
	var nextIdx uint8
	var n uint32
	if value == uint8(st&1) {
		if a < qe {
			a = qe
			n = uint32(st>>24) & 15
		} else {
			c += qe
			n = (2 - (a >> 14)) & 3
		}
		nextIdx = uint8(st >> 8)
	} else {
		if a < qe {
			c += qe
			n = (2 - (a >> 14)) & 3
		} else {
			a = qe
			n = uint32(st>>24) & 15
		}
		nextIdx = uint8(st >> 16)
	}
	nextSt := mqEncPackedStates[nextIdx]
	if n < ct {
		return nextSt, a << (n & 15), c << (n & 15), ct - n
	}
	a, c, ct = e.renormEncReg(a, c, ct, n)
	return nextSt, a, c, ct
}

// encodeUniformMQReg 无状态内联编码永不转移的cx=18等概率上下文，零states与转移表访存
// 入参: value 二值符号, a 当前区间长度, c 当前码寄存器, ct 剩余有效位数
// 返回: uint32 更新后的区间长度, uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (e *mqEncoder) encodeUniformMQReg(value uint8, a, c, ct uint32) (uint32, uint32, uint32) {
	na := a - mqUniformQe
	var n uint32
	if value == 0 {
		if na >= 0x8000 {
			return na, c + mqUniformQe, ct
		}
		if na < mqUniformQe {
			a = mqUniformQe
			n = 1
		} else {
			a = na
			c += mqUniformQe
			n = (2 - (na >> 14)) & 3
		}
	} else if na < mqUniformQe {
		a = na
		c += mqUniformQe
		n = (2 - (na >> 14)) & 3
	} else {
		a = mqUniformQe
		n = 1
	}
	if n < ct {
		return a << (n & 3), c << (n & 3), ct - n
	}
	return e.renormEncReg(a, c, ct, n)
}

// encodeZeroAggBatch 使用47项定点倒数表无除法批量编码cx=17的连续全零聚合符号，与逐列标准编码逐比特等价
// 入参: count 连续零列数量, st17 上下文17的64位打包状态, a 当前区间长度, c 当前码寄存器, ct 剩余有效位数
// 返回: uint64 更新后的64位打包状态, uint32 区间长度, uint32 码寄存器, uint32 剩余有效位数
func (e *mqEncoder) encodeZeroAggBatch(count int, st17 uint64, a, c, ct uint32) (uint64, uint32, uint32, uint32) {
	for count > 0 {
		qe := uint32(st17 >> 48)
		if st17&1 == 0 {
			diff := a - 0x8000
			if diff >= qe {
				step := 1
				if qe < 0x1000 {
					inv := mqQeInv[(st17>>1)&63]
					step = min(count, int((uint64(diff)*uint64(inv))>>31))
				}
				delta := uint32(step) * qe
				a -= delta
				c += delta
				count -= step
				continue
			}
		}
		st17, a, c, ct = e.encodeSlowStateReg(0, st17, a-qe, c, ct)
		count--
	}
	return st17, a, c, ct
}

// renormEncReg 以全寄存器参数处理跨字节边界的批量编码归一化与字节输出
// 入参: a 区间长度, c 当前码寄存器, ct 剩余有效位数, n 待左移位数
// 返回: uint32 更新后的区间长度, uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (e *mqEncoder) renormEncReg(a, c, ct, n uint32) (uint32, uint32, uint32) {
	a <<= n & 15
	for {
		s := min(n, ct)
		c <<= s & 31
		ct -= s
		n -= s
		if ct == 0 {
			c, ct = e.byteOutReg(c)
		}
		if n == 0 {
			return a, c, ct
		}
	}
}

// byteOutReg 处理进位与0xFF位填充并通过寄存器返回更新后的码寄存器和计数
// 入参: c 当前码寄存器
// 返回: uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (e *mqEncoder) byteOutReg(c uint32) (uint32, uint32) {
	e.bitsOut += int(e.ctInit)
	data := e.data
	last := len(data) - 1
	b := data[last]
	if b != 255 && c&0x08000000 != 0 {
		b++
		data[last] = b
		c &= 0x07ffffff
	}
	if b == 255 {
		e.data = append(data, byte(c>>20))
		e.ctInit = 7
		return c & 0x000fffff, 7
	}
	e.data = append(data, byte(c>>19))
	e.ctInit = 8
	return c & 0x0007ffff, 8
}

// shifts 返回编码器自初始化以来的累计归一化移位次数
// 返回: int 累计移位次数
func (e *mqEncoder) shifts() int {
	return e.bitsOut + int(e.ctInit) - int(e.ct)
}

// byteOut 处理进位及0xFF后的位填充
func (e *mqEncoder) byteOut() {
	e.bitsOut += int(e.ctInit)
	last := len(e.data) - 1
	if e.data[last] != 255 && e.c&0x08000000 != 0 {
		e.data[last]++
		e.c &= 0x07ffffff
	}
	if e.data[last] == 255 {
		e.data = append(e.data, byte(e.c>>20))
		e.c &= 0x000fffff
		e.ct = 7
		e.ctInit = 7
	} else {
		e.data = append(e.data, byte(e.c>>19))
		e.c &= 0x0007ffff
		e.ct = 8
		e.ctInit = 8
	}
}

// finish 终止码段并返回编码数据，不包含前导进位缓冲
// 返回: []byte 编码数据
func (e *mqEncoder) finish() []byte {
	end := e.c + e.a
	e.c |= 0xffff
	if e.c >= end {
		e.c -= 0x8000
	}
	e.c <<= e.ct
	e.byteOut()
	e.c <<= e.ct
	e.byteOut()
	length := len(e.data)
	if e.data[length-1] == 255 {
		length--
	}
	return e.data[1:length]
}

// finishPredictable 按T.800规定输出可预测终止码段
// 返回: []byte 编码数据
func (e *mqEncoder) finishPredictable() []byte {
	remaining := 12 - int(e.ct)
	for remaining > 0 {
		e.c <<= e.ct
		e.byteOut()
		remaining -= int(e.ct)
	}
	if e.data[len(e.data)-1] != 255 {
		e.byteOut()
	}
	return e.data[1 : len(e.data)-1]
}

// decode 在指定上下文中解码一个二值符号，单次64位访存前置单比较cLimit快速路径
// 入参: context 上下文索引
// 返回: uint8 二值符号
func (d *mqDecoder) decode(context int) uint8 {
	st := d.states[context]
	a := d.a - uint32(st>>32)
	if a > d.cLimit {
		d.a = a
		return uint8(st & 1)
	}
	value, _, _ := d.decodeSlowReg(context, a)
	return value
}

// decodeSlowReg 执行慢路径状态转移与批量归一化并写回上下文状态
// 入参: context 上下文索引, a 预减后的区间寄存器值
// 返回: uint8 二值符号, uint32 更新后的区间长度, uint32 更新后的快速路径阈值
func (d *mqDecoder) decodeSlowReg(context int, a uint32) (uint8, uint32, uint32) {
	bit, nextSt, na, cLimit := d.decodeSlowState(d.states[context], a)
	d.states[context] = nextSt
	return bit, na, cLimit
}

// decodeSlowState 无上下文访存处理MQ慢路径状态转移与批量归一化，供调用方寄存器化持有状态
// 入参: st 当前64位打包状态, a 预减后的区间寄存器值
// 返回: uint8 二值符号, uint64 更新后的打包状态, uint32 更新后的区间长度, uint32 更新后的快速路径阈值
func (d *mqDecoder) decodeSlowState(st uint64, a uint32) (uint8, uint64, uint32, uint32) {
	bit, nextSt, na, c, ct, cLimit := d.decodeSlowStateReg(st, a, d.c, d.ct, d.cLimit)
	d.a, d.c, d.ct, d.cLimit = na, c, ct, cLimit
	return bit, nextSt, na, cLimit
}

// decodeUniform2Reg 全寄存器连续解码两个cx=18等概率上下文位并返回2位游程值
// 入参: a 当前区间寄存器值, c 当前反相码字寄存器, ct 剩余可用位数, cLimit 快速路径阈值
// 返回: int 2位游程值, uint32 更新后的区间长度, uint64 更新后的码字寄存器, uint32 更新后的剩余可用位数, uint32 更新后的快速路径阈值
func (d *mqDecoder) decodeUniform2Reg(a uint32, c uint64, ct, cLimit uint32) (int, uint32, uint64, uint32, uint32) {
	var run int
	for range 2 {
		a -= mqUniformQeShifted
		var bit uint8
		if a <= cLimit {
			if cLimit == ^uint32(0) {
				d.c, d.ct = c, ct
				bit, _, a, cLimit = d.decodeSlowStd(mqPackedStates[46<<1], a)
				c, ct = d.c, d.ct
			} else {
				var shift uint32
				if uint32(c>>32) >= a {
					c -= uint64(a) << 32
					if a >= mqUniformQeShifted {
						bit = 1
					}
					a = mqUniformQeShifted
					shift = 1
				} else {
					if a < mqUniformQeShifted {
						bit = 1
					}
					shift = (2 - (a >> 30)) & 3
				}
				shift &= 3
				a <<= shift
				if shift <= ct {
					c <<= shift
					ct -= shift
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				} else {
					c, ct = d.renormBytes(a, c, ct, shift)
					if d.stdMode {
						cLimit = ^uint32(0)
					} else {
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					}
				}
			}
		}
		run = run<<1 | int(bit)
	}
	return run, a, c, ct, cLimit
}

// decodeUniform4Reg 全寄存器连续解码四个cx=18等概率上下文位并返回4位符号值
// 入参: a 当前区间寄存器值, c 当前反相码字寄存器, ct 剩余可用位数, cLimit 快速路径阈值
// 返回: uint8 4位符号值, uint32 更新后的区间长度, uint64 更新后的码字寄存器, uint32 更新后的剩余可用位数, uint32 更新后的快速路径阈值
func (d *mqDecoder) decodeUniform4Reg(a uint32, c uint64, ct, cLimit uint32) (uint8, uint32, uint64, uint32, uint32) {
	var sym uint8
	for range 4 {
		a -= mqUniformQeShifted
		var bit uint8
		if a <= cLimit {
			if cLimit == ^uint32(0) {
				d.c, d.ct = c, ct
				bit, _, a, cLimit = d.decodeSlowStd(mqPackedStates[46<<1], a)
				c, ct = d.c, d.ct
			} else {
				var shift uint32
				if uint32(c>>32) >= a {
					c -= uint64(a) << 32
					if a >= mqUniformQeShifted {
						bit = 1
					}
					a = mqUniformQeShifted
					shift = 1
				} else {
					if a < mqUniformQeShifted {
						bit = 1
					}
					shift = (2 - (a >> 30)) & 3
				}
				shift &= 3
				a <<= shift
				if shift <= ct {
					c <<= shift
					ct -= shift
					cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
				} else {
					c, ct = d.renormBytes(a, c, ct, shift)
					if d.stdMode {
						cLimit = ^uint32(0)
					} else {
						cLimit = max(uint32(c>>32), mqDefaultAShifted-1)
					}
				}
			}
		}
		sym = sym<<1 | bit
	}
	return sym, a, c, ct, cLimit
}

// decodeSlowStateReg 全寄存器执行MQ慢路径状态转移与批量归一化，供冷慢路径收口复用
// 入参: st 当前64位打包状态, a 预减后的区间寄存器值, c 当前码字寄存器, ct 剩余可用位数, cLimit 快速路径阈值
// 返回: uint8 二值符号, uint64 更新后的打包状态, uint32 区间长度, uint64 码字寄存器, uint32 剩余可用位数, uint32 快速路径阈值
func (d *mqDecoder) decodeSlowStateReg(st uint64, a uint32, c uint64, ct, cLimit uint32) (uint8, uint64, uint32, uint64, uint32, uint32) {
	if cLimit == ^uint32(0) {
		return d.decodeSlowStdReg(st, a, c, ct)
	}
	qeValue := uint32(st >> 32)
	var shift uint32
	var bit uint8
	var nextIdx uint8
	if uint32(c>>32) >= a {
		c -= uint64(a) << 32
		if a < qeValue {
			bit = uint8(st & 1)
			nextIdx = uint8(st >> 8)
		} else {
			bit = uint8(st&1) ^ 1
			nextIdx = uint8(st >> 16)
		}
		a = qeValue
		shift = uint32(st>>24) & 15
	} else {
		if a < qeValue {
			bit = uint8(st&1) ^ 1
			nextIdx = uint8(st >> 16)
		} else {
			bit = uint8(st & 1)
			nextIdx = uint8(st >> 8)
		}
		shift = (2 - (a >> 30)) & 3
	}
	nextSt := mqPackedStates[nextIdx]
	shift &= 15
	a <<= shift
	if shift <= ct {
		c <<= shift
		ct -= shift
		return bit, nextSt, a, c, ct, max(uint32(c>>32), mqDefaultAShifted-1)
	}
	c, ct = d.renormBytes(a, c, ct, shift)
	if d.stdMode {
		return bit, nextSt, a, c, ct, ^uint32(0)
	}
	return bit, nextSt, a, c, ct, max(uint32(c>>32), mqDefaultAShifted-1)
}

// decodeSlowCtxReg 全寄存器执行MQ慢路径解码并写回上下文状态
// 入参: cx 上下文索引, a 预减后的区间寄存器值, c 当前码字寄存器, ct 剩余可用位数, cLimit 快速路径阈值
// 返回: uint8 二值符号, uint32 区间长度, uint64 码字寄存器, uint32 剩余可用位数, uint32 快速路径阈值
func (d *mqDecoder) decodeSlowCtxReg(cx int, a uint32, c uint64, ct, cLimit uint32) (uint8, uint32, uint64, uint32, uint32) {
	bit, nextSt, a, c, ct, cLimit := d.decodeSlowStateReg(d.states[cx], a, c, ct, cLimit)
	d.states[cx] = nextSt
	return bit, a, c, ct, cLimit
}

// decodeSlowStdReg 全寄存器封装正相精确回退解码
// 入参: st 当前64位打包状态, a 预减后的区间寄存器值, c 当前正相码字寄存器, ct 剩余可用位数
// 返回: uint8 二值符号, uint64 更新后的打包状态, uint32 更新后的区间长度, uint64 更新后的码字寄存器, uint32 更新后的剩余可用位数, uint32 固定最大阈值
func (d *mqDecoder) decodeSlowStdReg(st uint64, a uint32, c uint64, ct uint32) (uint8, uint64, uint32, uint64, uint32, uint32) {
	d.c, d.ct = c, ct
	bit, nextSt, na, cLimit := d.decodeSlowStd(st, a)
	return bit, nextSt, na, d.c, d.ct, cLimit
}

// renormBytes 在64位反相码字寄存器内批量补充字节完成算术解码归一化
// 入参: a 已左移对齐的区间寄存器值, c 当前反相码字寄存器, ct 剩余可用位数, shift 需左移位数
// 返回: uint64 更新后的码字寄存器, uint32 剩余可用位数
func (d *mqDecoder) renormBytes(a uint32, c uint64, ct, shift uint32) (uint64, uint32) {
	data := d.data
	size := len(data)
	pos := d.position
	b := d.b
	if b != 0xff && pos+4 < size {
		inv := ^binary.BigEndian.Uint32(data[pos+1:])
		if (inv-0x01010101)&^inv&0x80808080 == 0 {
			d.position = pos + 4
			d.b = 0
			c |= uint64(inv) << (16 - ct)
			return c << shift, ct + 32 - shift
		}
	}
	c <<= ct
	shift -= ct
	for {
		if b != 0xff && pos+4 < size {
			inv := ^binary.BigEndian.Uint32(data[pos+1:])
			if (inv-0x01010101)&^inv&0x80808080 == 0 {
				d.position = pos + 4
				d.b = 0
				return (c | (uint64(inv) << 16)) << shift, 32 - shift
			}
		}
		var add uint32
		if b == 0xff {
			b1 := byte(0xff)
			if pos+1 < size {
				b1 = data[pos+1]
			}
			if b1 > 0x8f {
				add = 8
			} else {
				pos++
				b = b1
				if b1 <= 0x7f {
					c += uint64(0x7f-b1) << 41
					add = 7
				} else {
					sub := uint64(b1-0x7f) << 41
					if c >= sub {
						c -= sub
						add = 7
					} else {
						d.stdMode = true
						d.position = pos
						d.b = b
						cStd := (uint64(a>>shift) << 32) - c - (uint64(1) << 48) + (uint64(b1) << 41)
						if shift <= 7 {
							return cStd << shift, 7 - shift
						}
						return d.renormBytesStd(cStd<<7, 0, shift-7)
					}
				}
			}
		} else {
			if pos < size {
				pos++
			}
			if pos < size {
				b = data[pos]
			} else {
				b = 0xff
			}
			c += uint64(b^0xff) << 40
			add = 8
		}
		if shift <= add {
			d.position = pos
			d.b = b
			return c << shift, add - shift
		}
		c <<= add
		shift -= add
	}
}

// decodeSlowStd 在非法填充进位导致标准码字超过区间上限时回退为正相精确解码
// 入参: st 当前64位打包状态, a 预减后的区间寄存器值
// 返回: uint8 二值符号, uint64 更新后的打包状态, uint32 更新后的区间长度, uint32 固定最大阈值
func (d *mqDecoder) decodeSlowStd(st uint64, a uint32) (uint8, uint64, uint32, uint32) {
	c := d.c
	qeValue := uint32(st >> 32)
	qe48 := uint64(qeValue) << 32
	mps := uint8(st & 1)
	cLtQe := c < qe48
	if !cLtQe && a >= mqDefaultAShifted {
		d.a = a
		d.c = c - qe48
		return mps, st, a, ^uint32(0)
	}
	aLtQe := a < qeValue
	var shift uint32
	if cLtQe {
		a = qeValue
		shift = uint32(uint8(st>>24)) & 15
	} else {
		c -= qe48
		shift = (2 - (a >> 30)) & 3
	}
	nextIdx := uint8(st >> 8)
	if cLtQe != aLtQe {
		mps ^= 1
		nextIdx = uint8(st >> 16)
	}
	nextSt := mqPackedStates[nextIdx]
	shift &= 15
	a <<= shift
	c, ct := d.renormBytesStd(c, d.ct, shift)
	d.a = a
	d.c = c
	d.ct = ct
	d.cLimit = ^uint32(0)
	return mps, nextSt, a, ^uint32(0)
}

// renormBytesStd 在正相精确回退模式下执行批量归一化与字节补充
// 入参: c 当前正相码字寄存器, ct 剩余可用位数, shift 需左移位数
// 返回: uint64 更新后的码字寄存器, uint32 剩余可用位数
func (d *mqDecoder) renormBytesStd(c uint64, ct, shift uint32) (uint64, uint32) {
	if shift <= ct {
		return c << shift, ct - shift
	}
	c <<= ct
	shift -= ct
	data := d.data
	size := len(data)
	pos := d.position
	b := d.b
	for {
		var add uint32
		if b == 0xff {
			b1 := byte(0xff)
			if pos+1 < size {
				b1 = data[pos+1]
			}
			if b1 > 0x8f {
				c += uint64(0xff) << 40
				add = 8
			} else {
				pos++
				b = b1
				c += uint64(b1) << 41
				add = 7
			}
		} else {
			if pos < size {
				pos++
			}
			if pos < size {
				b = data[pos]
			} else {
				b = 0xff
			}
			c += uint64(b) << 40
			add = 8
		}
		if shift <= add {
			d.position = pos
			d.b = b
			return c << shift, add - shift
		}
		c <<= add
		shift -= add
	}
}

// bit 读取一个旁路数据位
// 返回: uint8 数据位, error 错误信息
func (r *rawBits) bit() (uint8, error) {
	if r.remaining == 0 {
		stuffed := r.position > 0 && r.current == 255
		if r.position < len(r.data) {
			r.current = r.data[r.position]
			if stuffed && r.current&128 != 0 {
				return 0, FormatError("raw code-block stuffed bit")
			}
		} else {
			r.current = 255
		}
		r.position++
		r.remaining = 8
		if stuffed {
			r.remaining = 7
		}
	}
	r.remaining--
	return (r.current >> r.remaining) & 1, nil
}

// finishRaw 按码块终止方式补齐旁路位流
// 入参: predictable 是否使用可预测终止
func (w *packetWriter) finishRaw(predictable bool) {
	if predictable && (w.used > 0 || (len(w.data) > 0 && w.data[len(w.data)-1] == 255)) {
		capacity := uint8(8)
		if len(w.data) > 0 && w.data[len(w.data)-1] == 255 {
			capacity = 7
		}
		count := capacity - w.used
		for i := uint8(0); i < count; i++ {
			w.bit(i & 1)
		}
	}
	w.align()
}
