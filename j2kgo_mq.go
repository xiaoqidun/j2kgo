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
	return mqEncoder{a: 0x8000, ct: 12, ctInit: 12, states: initialMQStates(), data: []byte{0}}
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
	var n int
	if value == st&1 {
		if a < t.qe {
			a = t.qe
			n = int(t.qeShift)
		} else {
			c += t.qe
			n = 16 - bits.Len32(a)
		}
		e.states[context] = t.nmps
	} else {
		if a < t.qe {
			c += t.qe
			n = 16 - bits.Len32(a)
		} else {
			a = t.qe
			n = int(t.qeShift)
		}
		e.states[context] = t.nlps
	}
	if n < int(e.ct) {
		e.ct -= uint8(n)
		return a << n, c << n
	}
	e.a, e.c = a, c
	e.renormalizeBits(n)
	return e.a, e.c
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
		n = 2 - (a >> 14)
	}
	if n <= ct {
		return value, nextSt, a << n, c << n, ct - n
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
			c |= uint64(w) << (16 - ct)
			ct += 32
			d.position += 4
			return a << n, c << n, ct - n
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
		n := 2 - (na >> 14)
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
