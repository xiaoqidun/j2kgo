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
	"encoding/binary"
	"io"
	"math/bits"
)

// mqUniformQe与mqUniformQe48为cx=18等概率上下文的恒定概率估计值及其48位对齐形式
const (
	mqUniformQe   uint32 = 0x5601
	mqUniformQe48 uint64 = uint64(0x5601) << 48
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

// mqTransitions 合并概率状态与MPS位的预计算转移表
var mqTransitions = makeMQTransitions()

// mqProbability T.800表C.2的概率估计状态
type mqProbability struct {
	qe        uint32
	mps       uint8
	lps       uint8
	switchMPS bool
}

// mqTransition 概率估计值、左移值和后继合并状态
type mqTransition struct {
	qe48    uint64
	qe      uint32
	nmps    uint8
	nlps    uint8
	qeShift uint8
}

// mqEncoder MQ算术编码寄存器及上下文
type mqEncoder struct {
	a, c    uint32
	ct      uint8
	ctInit  uint8
	bitsOut int
	states  [19]uint8
	data    []byte
}

// mqDecoder MQ算术解码寄存器及上下文
type mqDecoder struct {
	c        uint64
	a        uint32
	ct       uint32
	states   [19]uint8
	data     []byte
	position int
}

// rawBits 读取算术编码旁路位流，允许码段末尾虚拟0xFF填充
type rawBits struct {
	data      []byte
	position  int
	current   byte
	remaining uint8
}

// makeMQTransitions 预计算合并状态索引的转移表
// 返回: [256]mqTransition 预计算转移表
func makeMQTransitions() [256]mqTransition {
	var table [256]mqTransition
	for i, p := range mqProbabilities {
		for mps := uint8(0); mps < 2; mps++ {
			nlps := p.lps<<1 | mps
			if p.switchMPS {
				nlps ^= 1
			}
			table[uint8(i)<<1|mps] = mqTransition{qe48: uint64(p.qe) << 48, qe: p.qe, nmps: p.mps<<1 | mps, nlps: nlps, qeShift: uint8(16 - bits.Len32(p.qe))}
		}
	}
	return table
}

// initialMQStates 初始化码块的19个上下文
// 返回: [19]uint8 上下文状态
func initialMQStates() [19]uint8 {
	var states [19]uint8
	states[0] = 4 << 1
	states[17] = 3 << 1
	states[18] = 46 << 1
	return states
}

// newMQEncoder 初始化MQ编码器
// 返回: mqEncoder 算术编码器
func newMQEncoder() mqEncoder {
	buf := make([]byte, 1, 256)
	return mqEncoder{a: 0x8000, ct: 12, ctInit: 12, states: initialMQStates(), data: buf}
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
	return mqEncoder{a: 0x8000, ct: 12, ctInit: 12, states: initialMQStates(), data: buf}
}

// newMQDecoder 初始化只读MQ解码器，不覆盖输入末尾字节
// 入参: data 编码数据
// 返回: mqDecoder 算术解码器, error 错误信息
func newMQDecoder(data []byte) (mqDecoder, error) {
	if len(data) == 0 {
		return mqDecoder{}, io.ErrUnexpectedEOF
	}
	d := mqDecoder{c: uint64(data[0]) << 48, a: 0x8000, states: initialMQStates(), data: data}
	d.byteIn()
	d.c <<= 7
	d.ct -= 7
	return d, nil
}

// encode 在指定上下文中编码一个二值符号，前置无归一化MPS快速路径
// 入参: context 上下文索引, value 二值符号
func (e *mqEncoder) encode(context int, value uint8) {
	st := e.states[context]
	t := &mqTransitions[st]
	a := e.a - t.qe
	if value == st&1 && a >= 0x8000 {
		e.a = a
		e.c += t.qe
		return
	}
	e.a, e.c = e.encodeSlowReg(context, value, st, t, a, e.c)
}

// encodeSlowReg 通过寄存器参数和返回值处理状态转移与批量归一化，减少内存写回
// 入参: context 上下文索引, value 二值符号, st 当前状态, t 转移表项, a 扣除Qe后的区间长度, c 当前码寄存器
// 返回: uint32 更新后的区间长度, uint32 更新后的码寄存器
func (e *mqEncoder) encodeSlowReg(context int, value, st uint8, t *mqTransition, a, c uint32) (uint32, uint32) {
	nextSt, na, nc, nct := e.encodeSlowStateReg(value, st, t, a, c, uint32(e.ct))
	e.states[context] = nextSt
	e.ct = uint8(nct)
	return na, nc
}

// encodeSlowStateReg 无上下文访存处理MQ编码慢路径状态转移与批量归一化，返回更新后的合并状态与寄存器
// 入参: value 二值符号, st 当前状态, t 转移表项, a 扣除Qe后的区间长度, c 当前码寄存器, ct 剩余有效位数
// 返回: uint8 更新后的合并状态, uint32 更新后的区间长度, uint32 更新后的码寄存器, uint32 更新后的剩余有效位数
func (e *mqEncoder) encodeSlowStateReg(value, st uint8, t *mqTransition, a, c, ct uint32) (uint8, uint32, uint32, uint32) {
	var nextSt uint8
	var n uint32
	if value == st&1 {
		if a < t.qe {
			a = t.qe
			n = uint32(t.qeShift) & 15
		} else {
			c += t.qe
			n = (2 - (a >> 14)) & 3
		}
		nextSt = t.nmps
	} else {
		if a < t.qe {
			c += t.qe
			n = (2 - (a >> 14)) & 3
		} else {
			a = t.qe
			n = uint32(t.qeShift) & 15
		}
		nextSt = t.nlps
	}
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

// encodeZeroAggBatch 批量编码cx=17的连续全零聚合符号，与逐列标准编码逐比特等价
// 入参: count 连续零列数量, st17 上下文17状态, t17 上下文17转移表项, a 当前区间长度, c 当前码寄存器, ct 剩余有效位数
// 返回: uint8 更新后状态, *mqTransition 更新后转移表项, uint32 区间长度, uint32 码寄存器, uint32 剩余有效位数
func (e *mqEncoder) encodeZeroAggBatch(count int, st17 uint8, t17 *mqTransition, a, c, ct uint32) (uint8, *mqTransition, uint32, uint32, uint32) {
	for count > 0 {
		qe := t17.qe
		if st17&1 == 0 {
			diff := a - 0x8000
			if diff >= qe {
				step := 1
				if qe < 0x1000 {
					step = min(count, int(diff/qe))
				}
				delta := uint32(step) * qe
				a -= delta
				c += delta
				count -= step
				continue
			}
		}
		st17, a, c, ct = e.encodeSlowStateReg(0, st17, t17, a-qe, c, ct)
		t17 = &mqTransitions[st17]
		count--
	}
	return st17, t17, a, c, ct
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

// renormalizeBits 处理跨字节边界的批量编码区间归一化与字节输出
// 入参: n 待左移位数
func (e *mqEncoder) renormalizeBits(n int) {
	e.a <<= n
	for {
		s := min(n, int(e.ct))
		e.c <<= s
		e.ct -= uint8(s)
		n -= s
		if e.ct == 0 {
			e.byteOut()
		}
		if n == 0 {
			return
		}
	}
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

// decode 在指定上下文中解码一个二值符号，前置无归一化MPS快速路径
// 入参: context 上下文索引
// 返回: uint8 二值符号
func (d *mqDecoder) decode(context int) uint8 {
	st := d.states[context]
	t := &mqTransitions[st]
	a := d.a - t.qe
	if d.c >= t.qe48 && a >= 0x8000 {
		d.a = a
		d.c -= t.qe48
		return st & 1
	}
	var value uint8
	value, d.a, d.c, d.ct = d.decodeSlowReg(context, st, t, a, d.c, d.ct)
	return value
}

// decodeSlowReg 通过寄存器参数和返回值处理状态转移、批量归一化及4字节无0xFF SWAR快速补字节
// 入参: context 上下文索引, st 当前状态, t 转移表项, a 扣除Qe后的区间长度, c 当前64位码寄存器, ct 剩余有效位数
// 返回: uint8 二值符号, uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (d *mqDecoder) decodeSlowReg(context int, st uint8, t *mqTransition, a uint32, c uint64, ct uint32) (uint8, uint32, uint64, uint32) {
	value, nextSt, na, nc, nct := d.decodeSlowStateReg(st, t, a, c, ct)
	d.states[context] = nextSt
	return value, na, nc, nct
}

// decodeSlowStateReg 无上下文访存处理MQ慢路径状态转移与批量归一化，返回更新后的合并状态供调用方寄存器化持有
// 入参: st 当前状态, t 转移表项, a 扣除Qe后的区间长度, c 当前64位码寄存器, ct 剩余有效位数
// 返回: uint8 二值符号, uint8 更新后的合并状态, uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (d *mqDecoder) decodeSlowStateReg(st uint8, t *mqTransition, a uint32, c uint64, ct uint32) (uint8, uint8, uint32, uint64, uint32) {
	value := st & 1
	var nextSt uint8
	var n uint32
	if c < t.qe48 {
		if a < t.qe {
			nextSt = t.nmps
		} else {
			value ^= 1
			nextSt = t.nlps
		}
		a = t.qe
		n = uint32(t.qeShift)
	} else {
		c -= t.qe48
		if a < t.qe {
			value ^= 1
			nextSt = t.nlps
		} else {
			nextSt = t.nmps
		}
		n = (2 - (a >> 14)) & 3
	}
	if n <= ct {
		return value, nextSt, a << (n & 15), c << (n & 15), ct - n
	}
	a, c, ct = d.renormSlowReg(a, c, ct, n)
	return value, nextSt, a, c, ct
}

// renormSlowReg 处理剩余有效位不足时的4字节无0xFF SWAR快补或逐字节归一化
// 入参: a 区间长度, c 当前64位码寄存器, ct 剩余有效位数, n 待左移位数
// 返回: uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (d *mqDecoder) renormSlowReg(a uint32, c uint64, ct, n uint32) (uint32, uint64, uint32) {
	if d.position+4 < len(d.data) && d.data[d.position] != 255 {
		w := binary.BigEndian.Uint32(d.data[d.position+1:])
		if (^w-0x01010101)&w&0x80808080 == 0 {
			c |= uint64(w) << ((16 - ct) & 63)
			ct += 32
			d.position += 4
			s := n & 15
			return a << s, c << s, ct - n
		}
	}
	d.a, d.c, d.ct = a, c, ct
	d.renormalizeBits(int(n))
	return d.a, d.c, d.ct
}

// refillReg 预补至少need位到64位码寄存器，优先4字节无0xFF SWAR快补以支持无状态内联解码
// 入参: c 当前64位码寄存器, ct 剩余有效位数, need 最少所需有效位数
// 返回: uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func (d *mqDecoder) refillReg(c uint64, ct, need uint32) (uint64, uint32) {
	if d.position+4 < len(d.data) && d.data[d.position] != 255 {
		w := binary.BigEndian.Uint32(d.data[d.position+1:])
		if (^w-0x01010101)&w&0x80808080 == 0 {
			c |= uint64(w) << (16 - ct)
			d.position += 4
			return c, ct + 32
		}
	}
	for ct < need {
		if d.position+1 < len(d.data) {
			current := d.data[d.position]
			next := d.data[d.position+1]
			if current != 255 {
				d.position++
				c += uint64(next) << (40 - ct)
				ct += 8
				continue
			}
			if next > 0x8f {
				c += uint64(0xff) << (40 - ct)
				ct += 8
				continue
			}
			d.position++
			c += uint64(next) << (41 - ct)
			ct += 7
			continue
		}
		if d.position < len(d.data) && d.data[d.position] != 255 {
			d.position++
		}
		c += uint64(0xff) << (40 - ct)
		ct += 8
	}
	return c, ct
}

// decodeUniformMQReg 无状态内联解码永不转移的cx=18等概率上下文，调用前保证ct不少于2，零mq.states与转移表访存
// 入参: a 区间长度, c 当前64位码寄存器, ct 剩余有效位数
// 返回: uint8 二值符号, uint32 更新后的区间长度, uint64 更新后的64位码寄存器, uint32 更新后的剩余有效位数
func decodeUniformMQReg(a uint32, c uint64, ct uint32) (uint8, uint32, uint64, uint32) {
	na := a - mqUniformQe
	if c >= mqUniformQe48 {
		c -= mqUniformQe48
		if na >= 0x8000 {
			return 0, na, c, ct
		}
		n := (2 - (na >> 14)) & 3
		return uint8((na - mqUniformQe) >> 31), na << n, c << n, ct - n
	}
	return uint8((mqUniformQe - 1 - na) >> 31), mqUniformQe << 1, c << 1, ct - 1
}

// renormalizeBits 处理跨字节边界的批量解码区间归一化与逐字节补充
// 入参: n 待左移位数
func (d *mqDecoder) renormalizeBits(n int) {
	d.a <<= n
	for {
		if d.ct == 0 {
			d.byteIn()
		}
		s := min(n, int(d.ct))
		d.c <<= s
		d.ct -= uint32(s)
		n -= s
		if n == 0 {
			return
		}
	}
}

// byteIn 按标记边界规则读取字节到64位码寄存器低位，码段之外使用虚拟0xFF填充
func (d *mqDecoder) byteIn() {
	if d.position+1 < len(d.data) {
		current := d.data[d.position]
		next := d.data[d.position+1]
		if current != 255 {
			d.position++
			d.c += uint64(next) << 40
			d.ct = 8
			return
		}
		if next > 0x8f {
			d.c += uint64(0xff) << 40
			d.ct = 8
			return
		}
		d.position++
		d.c += uint64(next) << 41
		d.ct = 7
		return
	}
	if d.position < len(d.data) && d.data[d.position] != 255 {
		d.position++
	}
	d.c += uint64(0xff) << 40
	d.ct = 8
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
