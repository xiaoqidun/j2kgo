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
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"image"
	"io"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// inputChunkSize 为顺序输入分配的缓存块大小，单位为字节
const inputChunkSize = 32 << 10

// 小波与重建切片细粒度分桶池边界，采用12.5%阶梯步长，单块上限16MiB防止超大缓冲常驻
const (
	poolMinShift        = 10
	poolSubBits         = 3
	poolSubCount        = 1 << poolSubBits
	poolMaxBytes        = 16 << 20
	poolMaxByteElems    = poolMaxBytes
	poolMax32Elems      = poolMaxBytes / 4
	poolMax64Elems      = poolMaxBytes / 8
	poolByteBuckets     = 1 + (24-poolMinShift)*poolSubCount
	pool32Buckets       = 1 + (22-poolMinShift)*poolSubCount
	pool64Buckets       = 1 + (21-poolMinShift)*poolSubCount
	blockTaskPoolMaxCap = 4096
	packetStreamBuf     = 8192
)

// 并行解码的调度器和单个工作Goroutine预留内存，单位为字节
const (
	decodePoolMemory   = 1024
	decodeWorkerMemory = 256
)

// 分桶切片池与工作缓冲池
var (
	int32SlicePool   = tieredSlicePool[int32]{buckets: make([]sync.Pool, pool32Buckets), maxElems: poolMax32Elems}
	float32SlicePool = tieredSlicePool[float32]{buckets: make([]sync.Pool, pool32Buckets), maxElems: poolMax32Elems}
	int64SlicePool   = tieredSlicePool[int64]{buckets: make([]sync.Pool, pool64Buckets), maxElems: poolMax64Elems}
	float64SlicePool = tieredSlicePool[float64]{buckets: make([]sync.Pool, pool64Buckets), maxElems: poolMax64Elems}
	bytePlanePool    = tieredSlicePool[byte]{buckets: make([]sync.Pool, poolByteBuckets), maxElems: poolMaxByteElems}
	blockScratchPool sync.Pool
	blockTaskPool    sync.Pool
	blockTaskBoxPool sync.Pool
	packetBufPool    sync.Pool
	emptyBytes       = []byte{}
)

// slicePoolBox 固定指针包装结构体，消除切片归还sync.Pool时的堆逃逸
type slicePoolBox[T any] struct {
	data []T
}

// tieredSlicePool 12.5%细粒度阶梯分桶的有界切片池
type tieredSlicePool[T any] struct {
	buckets  []sync.Pool
	boxes    sync.Pool
	maxElems int
}

// inputSource 提供随机读取，支持内存切片零拷贝与顺序分块缓存
type inputSource struct {
	r         io.ReaderAt
	data      []byte
	base      int64
	size      int64
	chunks    [][]byte
	chunkSize int
}

// contextReaderAt 为随机读取提供上下文取消检查
type contextReaderAt struct {
	ctx    context.Context
	source *inputSource
}

// tileDecoding 保存单瓦片可复用的码字位置、重建参数及低频码块缓存
type tileDecoding struct {
	params     tileParameters
	layouts    []componentLayout
	memory     uint64
	truncated  bool
	blockCache *regionBlockCache
}

// packetBits 使用64位寄存器位缓冲与SWAR探测读取数据包头并处理0xFF位填充
type packetBits struct {
	data     []byte
	stream   *packetByteReader
	packed   *packedHeaders
	source   io.ByteReader
	position int
	buf      uint64
	nbits    uint8
	lastFF   bool
}

// packetWriter 按高位优先顺序写入数据包头
type packetWriter struct {
	data      []byte
	current   byte
	used      uint8
	last      byte
	length    int
	countOnly bool
}

// codestreamWriter 写入JP2容器和码流标记，支持取消操作
type codestreamWriter struct {
	ctx           context.Context
	w             io.Writer
	written       uint64
	tileLengths   *tileLengthEncoding
	packetLengths *mainPacketLengthEncoding
	packetHeaders *mainPacketHeaderEncoding
	measureOnly   bool
	markerBuffer  [16]byte
}

// blockScratch 保存单个工作Goroutine复用的码块缓冲、码字切片、MQ编码与率失真点缓冲
type blockScratch struct {
	block       *codeBlock
	codewordBuf []byte
	segmentsBuf []blockSegment
	mqBuf       []byte
	ptsBuf      []ratePoint
}

// blockTask 保存单个待解码码块的平坦任务参数，避免每码块分配闭包
type blockTask struct {
	block        *packetBlock
	bandBounds   image.Rectangle
	intersection image.Rectangle
	xOffset      int
	yOffset      int
	orientation  bandOrientation
	comp         uint16
	precision    int
	scale        float64
	memory       uint64
}

// decodeWork 记录码块任务数量、待处理样本数及最大工作缓冲大小
type decodeWork struct {
	count     int
	samples   uint64
	largest   uint64
	blockSize int
}

// bytesSliceCapture 捕获bytes.Reader.WriteTo直出的底层字节切片
type bytesSliceCapture struct {
	data  []byte
	calls int
}

// borrowBytesReader 通过值拷贝只读捕获bytes.Reader剩余底层切片，不修改原读取器游标
// 入参: br 字节读取器
// 返回: []byte 只读剩余切片, bool 是否零拷贝命中
func borrowBytesReader(br *bytes.Reader) ([]byte, bool) {
	if br == nil {
		return nil, false
	}
	size := int64(br.Len())
	if size < 0 {
		return nil, false
	}
	if size == 0 {
		return emptyBytes, true
	}
	local := *br
	var capture bytesSliceCapture
	if _, err := local.WriteTo(&capture); err != nil || capture.calls != 1 || int64(len(capture.data)) != size {
		return nil, false
	}
	return capture.data[:size:size], true
}

// newBytesInputSource 基于只读字节切片创建零拷贝输入源
// 入参: ctx 上下文, data 输入字节切片, limits 资源限制
// 返回: *inputSource 输入源, error 错误信息
func newBytesInputSource(ctx context.Context, data []byte, limits Limits) (*inputSource, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	limits = limits.normalized()
	if uint64(len(data)) > limits.MaxInputBytes {
		return nil, &LimitError{Resource: "input", Limit: limits.MaxInputBytes, Required: uint64(len(data))}
	}
	view := emptyBytes
	if len(data) > 0 {
		view = data[:len(data):len(data)]
	}
	return &inputSource{data: view, size: int64(len(data))}, nil
}

// newReaderAtInputSource 基于随机读取接口创建输入源，实现Bytes接口走零拷贝快路，其余仅通过ReadAt只读并发读取
// 入参: ctx 上下文, r 随机读取输入流, size 输入字节长度, limits 资源限制
// 返回: *inputSource 输入源, error 错误信息
func newReaderAtInputSource(ctx context.Context, r io.ReaderAt, size int64, limits Limits) (*inputSource, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("nil reader")
	}
	if br, ok := r.(*bytes.Reader); ok && br == nil {
		return nil, fmt.Errorf("nil reader")
	}
	if size < 0 {
		return nil, FormatError("input extent")
	}
	limits = limits.normalized()
	if uint64(size) > limits.MaxInputBytes {
		return nil, &LimitError{Resource: "input", Limit: limits.MaxInputBytes, Required: uint64(size)}
	}
	if raw, ok := r.(interface{ Bytes() []byte }); ok {
		b := raw.Bytes()
		if int64(len(b)) >= size {
			view := emptyBytes
			if size > 0 {
				view = b[:size:size]
			}
			return &inputSource{data: view, size: size}, nil
		}
	}
	return &inputSource{r: r, size: size}, nil
}

// newInputSource 创建输入源，不关闭调用方的输入流
// 输入支持随机读取且能确定长度时直接使用，查询后恢复读取位置；否则缓存顺序输入
// 入参: ctx 上下文, r 输入流, limits 资源限制
// 返回: *inputSource 输入源, error 错误信息
func newInputSource(ctx context.Context, r io.Reader, limits Limits) (*inputSource, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("nil reader")
	}
	limits = limits.normalized()
	if br, ok := r.(*bytes.Reader); ok {
		if br == nil {
			return nil, fmt.Errorf("nil reader")
		}
		size := int64(br.Len())
		base := br.Size() - size
		if base < 0 || size < 0 {
			return nil, FormatError("input extent")
		}
		if uint64(size) > limits.MaxInputBytes {
			return nil, &LimitError{Resource: "input", Limit: limits.MaxInputBytes, Required: uint64(size)}
		}
		if view, ok := borrowBytesReader(br); ok {
			return &inputSource{data: view, size: size}, nil
		}
		return &inputSource{r: br, base: base, size: size}, nil
	}
	if buf, ok := r.(*bytes.Buffer); ok {
		if buf == nil {
			return nil, fmt.Errorf("nil reader")
		}
		b := buf.Bytes()
		size := int64(len(b))
		if uint64(size) > limits.MaxInputBytes {
			return nil, &LimitError{Resource: "input", Limit: limits.MaxInputBytes, Required: uint64(size)}
		}
		view := emptyBytes
		if size > 0 {
			view = b[:size:size]
		}
		return &inputSource{data: view, size: size}, nil
	}
	if random, ok := r.(interface {
		io.ReaderAt
		io.Seeker
	}); ok {
		base, err := random.Seek(0, io.SeekCurrent)
		if err != nil {
			return bufferInput(ctx, r, limits)
		}
		end, endErr := random.Seek(0, io.SeekEnd)
		_, restoreErr := random.Seek(base, io.SeekStart)
		if restoreErr != nil {
			return nil, restoreErr
		}
		if endErr != nil {
			return bufferInput(ctx, r, limits)
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if base < 0 || end < base {
			return nil, FormatError("input extent")
		}
		if uint64(end-base) > limits.MaxInputBytes {
			return nil, &LimitError{Resource: "input", Limit: limits.MaxInputBytes, Required: uint64(end - base)}
		}
		if raw, ok := r.(interface{ Bytes() []byte }); ok {
			b := raw.Bytes()
			if int64(len(b)) == end {
				view := emptyBytes
				if end > base {
					view = b[base:end:end]
				}
				return &inputSource{data: view, size: end - base}, nil
			}
		}
		return &inputSource{r: random, base: base, size: end - base}, nil
	}
	return bufferInput(ctx, r, limits)
}

// bufferInput 按固定块缓存顺序输入，避免扩容时复制全部已读内容
// 入参: ctx 上下文, r 输入流, limits 资源限制
// 返回: *inputSource 输入缓存, error 错误信息
func bufferInput(ctx context.Context, r io.Reader, limits Limits) (*inputSource, error) {
	source := &inputSource{chunkSize: int(min(inputChunkSize, limits.MaxInputBytes, limits.MaxMemoryBytes))}
	budget := &layoutBudget{limit: limits.MaxMemoryBytes}
	for {
		var first [1]byte
		if err := readFullContext(ctx, r, first[:]); err != nil {
			if err == io.EOF {
				return source, nil
			}
			return nil, err
		}
		if _, err := checkTotal("input", uint64(source.size), 1, limits.MaxInputBytes); err != nil {
			return nil, err
		}
		length := min(uint64(source.chunkSize), limits.MaxInputBytes-uint64(source.size))
		if err := budget.add(length, 1); err != nil {
			return nil, err
		}
		block := make([]byte, int(length))
		block[0] = first[0]
		n, err := readIntoContext(ctx, r, block[1:])
		if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
			return nil, err
		}
		block = block[:n+1]
		var allocationErr error
		source.chunks, allocationErr = appendBudgeted(source.chunks, block, budget, 24)
		if allocationErr != nil {
			return nil, allocationErr
		}
		source.size += int64(len(block))
		if err != nil {
			return source, nil
		}
	}
}

// readFullContext 读满指定缓冲区，返回取消或读取错误
// 入参: ctx 上下文, r 输入流, data 目标缓冲
// 返回: error 错误信息
func readFullContext(ctx context.Context, r io.Reader, data []byte) error {
	_, err := readIntoContext(ctx, r, data)
	return err
}

// readIntoContext 读满目标缓冲区，连续空读达到上限时返回错误
// 入参: ctx 上下文, r 输入流, data 目标缓冲
// 返回: int 已读字节数, error 错误信息
func readIntoContext(ctx context.Context, r io.Reader, data []byte) (int, error) {
	read, empty := 0, 0
	for read < len(data) {
		if err := ctx.Err(); err != nil {
			return read, err
		}
		n, err := r.Read(data[read:])
		if n < 0 || n > len(data)-read {
			return read, fmt.Errorf("invalid reader count")
		}
		read += n
		if read == len(data) {
			return read, ctx.Err()
		}
		if err != nil {
			if err == io.EOF && read > 0 {
				err = io.ErrUnexpectedEOF
			}
			return read, err
		}
		if n == 0 {
			empty++
			if empty == 100 {
				return read, io.ErrNoProgress
			}
		} else {
			empty = 0
		}
	}
	return read, ctx.Err()
}

// appendBox 追加使用32位长度字段的JP2框
// 入参: target 目标缓冲, kind 类型标识, data 内容数据
// 返回: []byte 追加后的缓冲
func appendBox(target []byte, kind string, data []byte) []byte {
	target = binary.BigEndian.AppendUint32(target, uint32(len(data)+8))
	target = append(target, kind...)
	return append(target, data...)
}

// appendCodingStyle 写入COD和COC共用的分量编码参数
// 入参: data 目标缓冲, coding 编码参数
// 返回: []byte 编码数据
func appendCodingStyle(data []byte, coding codingStyle) []byte {
	wavelet := byte(0)
	if coding.reversible {
		wavelet = 1
	}
	data = append(data, byte(coding.levels), byte(bits.Len(uint(coding.blockSize.X))-3), byte(bits.Len(uint(coding.blockSize.Y))-3), byte(coding.style), wavelet)
	for _, size := range coding.precincts {
		data = append(data, byte(bits.Len(uint(size.X))-1)|byte(bits.Len(uint(size.Y))-1)<<4)
	}
	return data
}

// appendQuantization 写入QCD和QCC共用的量化参数
// 入参: data 目标缓冲, quant 量化参数
// 返回: []byte 编码数据
func appendQuantization(data []byte, quant quantization) []byte {
	data = append(data, byte(quant.guard<<5)|quant.kind)
	for _, step := range quant.steps {
		if quant.kind == 0 {
			data = append(data, byte(step.exponent<<3))
		} else {
			data = binary.BigEndian.AppendUint16(data, uint16(step.exponent<<11)|step.mantissa)
		}
	}
	return data
}

// encodedPrecision 将分量精度和符号标志编码为一个字节
// 入参: c 分量信息
// 返回: byte 精度与符号字段
func encodedPrecision(c ComponentInfo) byte {
	value := c.Precision - 1
	if c.Signed {
		value |= 128
	}
	return value
}

// appendComponentIndex 根据分量总数选择字段宽度并写入分量索引
// 入参: data 目标缓冲, index 分量索引, count 分量总数
// 返回: []byte 编码数据
func appendComponentIndex(data []byte, index, count int) []byte {
	if count >= 257 {
		return binary.BigEndian.AppendUint16(data, uint16(index))
	}
	return append(data, byte(index))
}

// sampleElemBytes 返回样本类型的单元素字节数
// 返回: uint64 字节数
func sampleElemBytes[T waveletSample]() uint64 {
	var zero T
	return uint64(unsafe.Sizeof(zero))
}

// poolBucketIndex 计算切片长度对应的12.5%细粒度阶梯分桶索引与对齐容量
// 入参: n 所需元素数, maxElems 最大可池化元素数上限
// 返回: int 分桶索引，不支持池化时返回-1, int 桶容量
func poolBucketIndex(n, maxElems int) (int, int) {
	if n <= 0 || n > maxElems {
		return -1, 0
	}
	if n <= 1<<poolMinShift {
		return 0, 1 << poolMinShift
	}
	k := bits.Len(uint(n-1)) - 1
	shift := k - poolSubBits
	sub := (n - 1 - (1 << k)) >> shift
	return 1 + (k-poolMinShift)*poolSubCount + sub, (1 << k) + (sub+1)<<shift
}

// poolBucketExact 校验切片容量是否为合法分桶容量并返回分桶索引
// 入参: c 切片容量, maxElems 最大可池化元素数上限
// 返回: int 分桶索引，不合法或超上限时返回-1
func poolBucketExact(c, maxElems int) int {
	if c == 1<<poolMinShift {
		return 0
	}
	if c < 1<<poolMinShift || c > maxElems {
		return -1
	}
	k := bits.Len(uint(c-1)) - 1
	shift := k - poolSubBits
	if c&((1<<shift)-1) != 0 {
		return -1
	}
	sub := (c-(1<<k))>>shift - 1
	return 1 + (k-poolMinShift)*poolSubCount + sub
}

// acquireInt32Slice 从有界分桶池借用指定长度的int32切片
// 入参: n 长度, zero 是否清零
// 返回: []int32 切片
func acquireInt32Slice(n int, zero bool) []int32 {
	return int32SlicePool.acquire(n, zero)
}

// releaseInt32Slice 将符合容量范围的int32切片归还分桶池
// 入参: s 切片
func releaseInt32Slice(s []int32) {
	int32SlicePool.release(s)
}

// acquireFloat32Slice 从有界分桶池借用指定长度的float32切片
// 入参: n 长度, zero 是否清零
// 返回: []float32 切片
func acquireFloat32Slice(n int, zero bool) []float32 {
	return float32SlicePool.acquire(n, zero)
}

// releaseFloat32Slice 将符合容量范围的float32切片归还分桶池
// 入参: s 切片
func releaseFloat32Slice(s []float32) {
	float32SlicePool.release(s)
}

// acquireInt64Slice 从有界分桶池借用指定长度的int64切片
// 入参: n 长度, zero 是否清零
// 返回: []int64 切片
func acquireInt64Slice(n int, zero bool) []int64 {
	return int64SlicePool.acquire(n, zero)
}

// releaseInt64Slice 将符合容量范围的int64切片归还分桶池
// 入参: s 切片
func releaseInt64Slice(s []int64) {
	int64SlicePool.release(s)
}

// acquireFloat64Slice 从有界分桶池借用指定长度的float64切片
// 入参: n 长度, zero 是否清零
// 返回: []float64 切片
func acquireFloat64Slice(n int, zero bool) []float64 {
	return float64SlicePool.acquire(n, zero)
}

// releaseFloat64Slice 将符合容量范围的float64切片归还分桶池
// 入参: s 切片
func releaseFloat64Slice(s []float64) {
	float64SlicePool.release(s)
}

// acquireBytePlane 从有界字节平面池借用指定长度的字节切片，超单块上限直接分配
// 入参: n 字节数, zero 是否清零
// 返回: []byte 字节切片
func acquireBytePlane(n int, zero bool) []byte {
	return bytePlanePool.acquire(n, zero)
}

// releaseBytePlane 将符合有界容量范围的字节平面切片归还池中，防止大内存常驻
// 入参: s 字节切片
func releaseBytePlane(s []byte) {
	bytePlanePool.release(s)
}

// acquireBlockTasks 从有界任务切片池借用指定容量的码块任务切片
// 入参: n 所需容量
// 返回: []blockTask 长度为零的任务切片
func acquireBlockTasks(n int) []blockTask {
	if raw := blockTaskPool.Get(); raw != nil {
		box := raw.(*slicePoolBox[blockTask])
		s := box.data
		box.data = nil
		blockTaskBoxPool.Put(box)
		if cap(s) >= n {
			return s[:0]
		}
	}
	return make([]blockTask, 0, n)
}

// releaseBlockTasks 清除指针引用后将符合容量上限的码块任务切片归还池中
// 入参: s 任务切片
func releaseBlockTasks(s []blockTask) {
	c := cap(s)
	if c == 0 || c > blockTaskPoolMaxCap {
		return
	}
	full := s[:c]
	clear(full)
	var box *slicePoolBox[blockTask]
	if raw := blockTaskBoxPool.Get(); raw != nil {
		box = raw.(*slicePoolBox[blockTask])
	} else {
		box = &slicePoolBox[blockTask]{}
	}
	box.data = full[:0]
	blockTaskPool.Put(box)
}

// acquireWaveletWork 从有界分桶池借用小波临时工作缓冲
// 入参: n 长度
// 返回: []T 工作缓冲
func acquireWaveletWork[T waveletSample](n int) []T {
	var zero T
	switch any(zero).(type) {
	case int32:
		return any(acquireInt32Slice(n, false)).([]T)
	case float32:
		return any(acquireFloat32Slice(n, false)).([]T)
	case int64:
		return any(acquireInt64Slice(n, false)).([]T)
	default:
		return any(acquireFloat64Slice(n, false)).([]T)
	}
}

// releaseWaveletWork 归还小波临时工作缓冲至分桶池
// 入参: s 工作缓冲
func releaseWaveletWork[T waveletSample](s []T) {
	switch v := any(s).(type) {
	case []int32:
		releaseInt32Slice(v)
	case []float32:
		releaseFloat32Slice(v)
	case []int64:
		releaseInt64Slice(v)
	case []float64:
		releaseFloat64Slice(v)
	}
}

// acquirePacketBuf 从池借用瓦片分段流式读取缓冲
// 返回: *[packetStreamBuf]byte 缓冲指针
func acquirePacketBuf() *[packetStreamBuf]byte {
	if raw := packetBufPool.Get(); raw != nil {
		return raw.(*[packetStreamBuf]byte)
	}
	return new([packetStreamBuf]byte)
}

// releasePacketBuf 归还瓦片分段流式读取缓冲
// 入参: b 缓冲指针
func releasePacketBuf(b *[packetStreamBuf]byte) {
	if b != nil {
		packetBufPool.Put(b)
	}
}

// acquireBlockScratch 从池借用或分配单工作Goroutine专属的码块与码字复用缓冲
// 入参: blockSize 所需码块样本数，零值表示不预分配码块缓冲
// 返回: *blockScratch 工作复用缓冲
func acquireBlockScratch(blockSize int) *blockScratch {
	var s *blockScratch
	if raw := blockScratchPool.Get(); raw != nil {
		s = raw.(*blockScratch)
	} else {
		s = &blockScratch{}
	}
	if blockSize > 0 && blockSize <= 4096 {
		if s.block == nil || cap(s.block.mag32) < 4096 {
			s.block = newScratchBlockBuffer(4096)
		}
	}
	return s
}

// releaseBlockScratch 清理引用后将工作复用缓冲归还池中，限制保留容量防止大内存滞留
// 入参: s 工作复用缓冲
func releaseBlockScratch(s *blockScratch) {
	if s == nil {
		return
	}
	if cap(s.segmentsBuf) > 64 {
		s.segmentsBuf = nil
	} else if cap(s.segmentsBuf) > 0 {
		clear(s.segmentsBuf[:cap(s.segmentsBuf)])
		s.segmentsBuf = s.segmentsBuf[:0]
	}
	if cap(s.codewordBuf) > 65536 {
		s.codewordBuf = nil
	} else {
		s.codewordBuf = s.codewordBuf[:0]
	}
	if cap(s.mqBuf) > 65536 {
		s.mqBuf = nil
	} else {
		s.mqBuf = s.mqBuf[:0]
	}
	if cap(s.ptsBuf) > 1024 {
		s.ptsBuf = nil
	} else {
		s.ptsBuf = s.ptsBuf[:0]
	}
	if s.block != nil {
		if cap(s.block.mag32) != 4096 {
			s.block = nil
		} else if cap(s.block.magnitude) > 4096 {
			s.block.magnitude = nil
		}
	}
	blockScratchPool.Put(s)
}

// resolveWorkers 解析并发上限，零值自动使用GOMAXPROCS，其余不超过GOMAXPROCS
// 入参: requested 请求并发上限，零值自动选择
// 返回: int 实际并发上限
func resolveWorkers(requested int) int {
	maximum := max(1, runtime.GOMAXPROCS(0))
	if requested <= 0 {
		return maximum
	}
	return min(maximum, requested)
}

// packetBlockMemory 估算码块解码所需内存，包含码字和工作缓冲
// 入参: source 输入源, block 码块, limit 内存上限
// 返回: uint64 所需内存, error 错误信息
func packetBlockMemory(source *inputSource, block *packetBlock, limit uint64) (uint64, error) {
	memory, err := checkedProduct("code-block memory", uint64(block.bounds.Dx()*block.bounds.Dy()), 11, limit)
	if err != nil {
		return 0, err
	}
	memory, err = checkTotal("code-block memory", memory, 512, limit)
	if err != nil {
		return 0, err
	}
	for _, segment := range block.segments {
		if segment.retained == 0 {
			break
		}
		memory, err = checkTotal("codeword memory", memory, 32, limit)
		if err != nil {
			return 0, err
		}
		for _, part := range segment.parts {
			if part.offset < 0 || part.length < 0 || part.offset > source.size || part.length > source.size-part.offset {
				return 0, FormatError("codeword input extent")
			}
			memory, err = checkTotal("codeword memory", memory, uint64(part.length), limit)
			if err != nil {
				return 0, err
			}
		}
	}
	return memory, nil
}

// decodePacketBlockWithScratch 在独立任务预算内复用工作缓冲读取并解码码块
// 入参: ctx 上下文, source 输入源, block 码块, band 子带方向, coding 编码方式, roi ROI移位量, precision 量化幅度位数, memory 任务内存预算, scratch 工作复用缓冲, reuseBlock 是否复用码块缓冲
// 返回: *codeBlock 解码系数, error 错误信息
func decodePacketBlockWithScratch(ctx context.Context, source *inputSource, block *packetBlock, band bandOrientation, coding CodeBlockStyle, roi uint8, precision int, memory uint64, scratch *blockScratch, reuseBlock bool) (*codeBlock, error) {
	work := uint64(block.bounds.Dx()*block.bounds.Dy())*11 + 512
	if work >= memory {
		return nil, &LimitError{Resource: "code-block memory", Limit: memory, Required: work + 1}
	}
	encoded, cwBuf, segBuf, err := loadPacketBlockInto(ctx, source, block, Limits{MaxMemoryBytes: memory - work}, scratch.codewordBuf, scratch.segmentsBuf)
	scratch.codewordBuf = cwBuf
	scratch.segmentsBuf = segBuf
	if err != nil {
		return nil, err
	}
	var buffer *codeBlock
	if reuseBlock {
		buffer = scratch.block
	}
	decoded, err := decodeCodeBlockBuffer(ctx, encoded, roi, precision, block.bounds.Dx(), block.bounds.Dy(), band, coding, Limits{MaxMemoryBytes: work}, buffer)
	if err != nil {
		return nil, err
	}
	return decoded, nil
}

// Write 捕获bytes.Reader.WriteTo单次直出的只读切片
// 入参: p 写入数据切片
// 返回: int 写入字节数, error 错误信息
func (w *bytesSliceCapture) Write(p []byte) (int, error) {
	w.calls++
	if w.calls == 1 {
		w.data = p
	}
	return len(p), nil
}

// ReadAt 使用绑定的上下文读取指定位置的数据
// 入参: data 目标缓冲, offset 相对输入起点的字节偏移
// 返回: int 已读字节数, error 错误信息
func (r contextReaderAt) ReadAt(data []byte, offset int64) (int, error) {
	return r.source.readAt(r.ctx, data, offset)
}

// DecodeBlocks 按瓦片顺序解码图块，各瓦片内按行遍历
// 回调依次执行，返回的图块互相独立；后续解码失败不影响已返回的图块，其内存不计入后续解码预算
// 入参: ctx 上下文, size 降低分辨率后的最大块尺寸，以参考网格点计，零值使用256×256, visit 图块回调，返回错误时停止解码
// 返回: error 错误信息
func (d *Decoder) DecodeBlocks(ctx context.Context, size image.Point, visit func(*Raster) error) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	if d.closed || d.index == nil || d.source == nil {
		return fmt.Errorf("decoder is closed")
	}
	if size == (image.Point{}) {
		size = image.Pt(256, 256)
	}
	if size.X <= 0 || size.Y <= 0 || visit == nil {
		return fmt.Errorf("invalid block size or callback")
	}
	d.clearTileCache()
	for index := range d.index.tiles {
		if err := d.decodeTileBlocks(ctx, index, size, visit); err != nil {
			return err
		}
	}
	return nil
}

// memory 计算输入缓存及切片描述信息占用的内存
// 返回: uint64 内存字节数
func (s *inputSource) memory() uint64 {
	used := uint64(cap(s.chunks)) * 24
	for _, chunk := range s.chunks {
		used += uint64(cap(chunk))
	}
	return used
}

// reader 返回绑定单次操作上下文的顺序读取器
// 入参: ctx 上下文
// 返回: io.Reader 读取器
func (s *inputSource) reader(ctx context.Context) io.Reader {
	return io.NewSectionReader(contextReaderAt{ctx: ctx, source: s}, 0, s.size)
}

// slice 在底层为连续内存字节切片时返回只读子切片，避免码字拷贝
// 入参: offset 相对输入起点的字节偏移, length 字节长度
// 返回: []byte 只读子切片, bool 是否命中零拷贝
func (s *inputSource) slice(offset, length int64) ([]byte, bool) {
	if length == 0 {
		return nil, true
	}
	if offset < 0 || length < 0 || offset > s.size || length > s.size-offset {
		return nil, false
	}
	if s.data != nil {
		end := offset + length
		return s.data[offset:end:end], true
	}
	if s.r == nil && s.chunkSize > 0 {
		chunkIndex := offset / int64(s.chunkSize)
		chunkOffset := offset % int64(s.chunkSize)
		chunk := s.chunks[chunkIndex]
		if chunkOffset+length <= int64(len(chunk)) {
			end := chunkOffset + length
			return chunk[chunkOffset:end:end], true
		}
	}
	return nil, false
}

// readAt 读取指定区间，不越过输入边界
// 入参: ctx 上下文, data 目标缓冲, offset 相对输入起点的字节偏移
// 返回: int 已读字节数, error 错误信息
func (s *inputSource) readAt(ctx context.Context, data []byte, offset int64) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if offset < 0 {
		return 0, fmt.Errorf("negative input offset")
	}
	if len(data) == 0 {
		return 0, nil
	}
	if offset >= s.size {
		return 0, io.EOF
	}
	length := min(int64(len(data)), s.size-offset)
	if s.data != nil {
		n := copy(data[:length], s.data[offset:offset+length])
		if n != len(data) {
			return n, io.EOF
		}
		return n, nil
	}
	if s.r != nil {
		n, err := s.r.ReadAt(data[:length], s.base+offset)
		if ctx.Err() != nil {
			return n, ctx.Err()
		}
		if err == nil && n != len(data) {
			err = io.EOF
		}
		return n, err
	}
	n := 0
	for int64(n) < length {
		if err := ctx.Err(); err != nil {
			return n, err
		}
		position := offset + int64(n)
		chunk := s.chunks[position/int64(s.chunkSize)]
		n += copy(data[n:length], chunk[position%int64(s.chunkSize):])
	}
	if n != len(data) {
		return n, io.EOF
	}
	return n, nil
}

// totalMemory 返回瓦片包索引与低频码块缓存的总内存占用
// 返回: uint64 总字节数
func (t *tileDecoding) totalMemory() uint64 {
	if t == nil {
		return 0
	}
	return t.memory + t.blockCache.memory()
}

// decodeTileBlocks 逐块重建单个瓦片，回调执行期间保留索引的内存占用
// 入参: ctx 上下文, index 瓦片索引, size 最大图块尺寸, visit 图块回调
// 返回: error 解码、回调或取消错误
func (d *Decoder) decodeTileBlocks(ctx context.Context, index int, size image.Point, visit func(*Raster) error) error {
	bounds := reduceBounds(d.index.tileBounds(index), d.options.Reduce)
	if bounds.Empty() {
		return nil
	}
	limits, err := d.decodeLimits(d.options.Limits)
	if err != nil {
		return err
	}
	tile, err := d.prepareTile(ctx, index, bounds, limits)
	if err != nil {
		return fmt.Errorf("tile %d: %w", index, err)
	}
	if tile.memory >= limits.MaxMemoryBytes {
		return &LimitError{Resource: "tile memory", Limit: limits.MaxMemoryBytes, Required: tile.memory + 1}
	}
	if rem := limits.MaxMemoryBytes - tile.memory; rem > 32768 {
		tile.blockCache = newRegionBlockCache(min(uint64(4<<20), rem/8))
	}
	d.stateMu.Lock()
	d.inFlightMem += tile.memory
	d.stateMu.Unlock()
	defer func() {
		d.stateMu.Lock()
		d.inFlightMem -= tile.memory
		d.stateMu.Unlock()
		if tile.blockCache != nil {
			tile.blockCache.clear()
			tile.blockCache = nil
		}
	}()
	for y := bounds.Min.Y; y < bounds.Max.Y; {
		bottom := y + min(size.Y, bounds.Max.Y-y)
		for x := bounds.Min.X; x < bounds.Max.X; {
			right := x + min(size.X, bounds.Max.X-x)
			available, err := d.decodeLimits(d.options.Limits)
			if err != nil {
				return err
			}
			block, err := d.decodeBlock(ctx, index, tile, image.Rect(x, y, right, bottom), available)
			if err != nil {
				return fmt.Errorf("tile %d block (%d,%d): %w", index, x, y, err)
			}
			err = d.visitBlock(block, visit)
			d.clearTileCache()
			if err != nil {
				return err
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			if d.closed || d.decoderMeta == nil {
				return fmt.Errorf("decoder is closed")
			}
			x = right
		}
		y = bottom
	}
	return nil
}

// decodeBlock 在剩余资源限制内重建图块及显示所需的相邻样本
// 入参: ctx 上下文, index 瓦片索引, tile 瓦片解码状态, bounds 图块边界, limits 剩余资源限制
// 返回: *Raster 图块, error 错误信息
func (d *Decoder) decodeBlock(ctx context.Context, index int, tile *tileDecoding, bounds image.Rectangle, limits Limits) (*Raster, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	info := d.info
	info.Bounds = bounds
	info = reduceResolution(info, d.options.Reduce)
	result, err := newRasterExtent(ctx, info, reduceBounds(d.info.Bounds, d.options.Reduce), d.options.Reduce, limits)
	if err != nil {
		return nil, err
	}
	live := rasterMetadataSize(info)
	for _, c := range result.components {
		live += uint64(len(c.data))
	}
	if live >= limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "block memory", Limit: limits.MaxMemoryBytes, Required: live + 1}
	}
	limits.MaxMemoryBytes -= live
	if tile.blockCache != nil {
		cacheLimit := min(uint64(4<<20), limits.MaxMemoryBytes/8)
		tile.blockCache.setLimit(cacheLimit)
		if cm := tile.blockCache.memory(); cm < limits.MaxMemoryBytes {
			limits.MaxMemoryBytes -= cm
		} else {
			tile.blockCache.setLimit(0)
		}
	}
	pool := d.borrowWaveletPool(d.options.Workers)
	defer d.returnWaveletPool(pool)
	if err := d.reconstructTileWorkersReduce(ctx, tile, result, d.options.Reduce, limits, d.options.Workers, pool); err != nil {
		return nil, err
	}
	if err := d.decodeSupportingTiles(ctx, result, d.options.Reduce, limits, index, pool); err != nil {
		return nil, err
	}
	return result, nil
}

// visitBlock 释放解码器锁后调用图块回调，允许回调查询或关闭解码器
// 入参: block 独立图块, visit 图块回调
// 返回: error 回调错误
func (d *Decoder) visitBlock(block *Raster, visit func(*Raster) error) error {
	d.mu.Unlock()
	defer d.mu.Lock()
	return visit(block)
}

// bit 读取一个有效数据位
// 返回: uint8 数据位, error 错误信息
func (r *packetBits) bit() (uint8, error) {
	if r.nbits == 0 {
		if err := r.refill(); err != nil {
			return 0, err
		}
	}
	b := uint8(r.buf >> 63)
	r.buf <<= 1
	r.nbits--
	return b, nil
}

// advance 推进底层连续读取源的游标位置
// 入参: n 前进字节数
func (r *packetBits) advance(n int) {
	if r.stream != nil {
		r.stream.start += n
		r.stream.position += int64(n)
		return
	}
	if r.packed != nil {
		r.packed.current.start += n
		r.packed.current.position += int64(n)
		r.packed.remaining -= int64(n)
		return
	}
	r.position += n
}

// rewind 将未消费的预读整字节精确退回底层读取源
// 入参: n 退回字节数
func (r *packetBits) rewind(n int) {
	if r.stream != nil {
		r.stream.start -= n
		r.stream.position -= int64(n)
		return
	}
	if r.packed != nil {
		r.packed.current.start -= n
		r.packed.current.position -= int64(n)
		r.packed.remaining += int64(n)
		return
	}
	r.position -= n
}

// readByteRaw 从底层源直接读取单个字节
// 返回: byte 数据字节, error 错误信息
func (r *packetBits) readByteRaw() (byte, error) {
	if r.stream != nil {
		value, err := r.stream.ReadByte()
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return value, err
	}
	if r.packed != nil {
		value, err := r.packed.ReadByte()
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return value, err
	}
	if r.source != nil {
		value, err := r.source.ReadByte()
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return value, err
	}
	if r.position == len(r.data) {
		return 0, io.ErrUnexpectedEOF
	}
	value := r.data[r.position]
	r.position++
	return value, nil
}

// refill 使用64位寄存器与SWAR探测批量装填最多56位，遇0xFF在位填充边界精确停靠
// 返回: error 错误信息
func (r *packetBits) refill() error {
	if r.lastFF {
		value, err := r.readByteRaw()
		if err != nil {
			return err
		}
		if value&128 != 0 {
			return FormatError("packet header stuffed bit")
		}
		r.buf |= uint64(value) << (57 - r.nbits)
		r.nbits += 7
		r.lastFF = false
		return nil
	}
	var slice []byte
	if r.stream != nil {
		if r.stream.start == r.stream.count {
			if err := r.stream.fill(); err != nil {
				if err == io.EOF {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		}
		slice = r.stream.data[r.stream.start:r.stream.count]
	} else if r.packed != nil {
		if r.packed.current.position == r.packed.current.end {
			return io.ErrUnexpectedEOF
		}
		if r.packed.current.start == r.packed.current.count {
			if err := r.packed.current.fill(); err != nil {
				if err == io.EOF {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		}
		slice = r.packed.current.data[r.packed.current.start:r.packed.current.count]
	} else if r.source != nil {
		value, err := r.source.ReadByte()
		if err != nil {
			if err == io.EOF {
				return io.ErrUnexpectedEOF
			}
			return err
		}
		r.buf |= uint64(value) << (56 - r.nbits)
		r.nbits += 8
		r.lastFF = value == 255
		return nil
	} else {
		if r.position >= len(r.data) {
			return io.ErrUnexpectedEOF
		}
		slice = r.data[r.position:]
	}
	if len(slice) >= 8 && r.nbits <= 8 {
		w := binary.BigEndian.Uint64(slice)
		inv7 := ^w | 0xff
		zMask := ^(((inv7 & 0x7f7f7f7f7f7f7f7f) + 0x7f7f7f7f7f7f7f7f) | inv7 | 0x7f7f7f7f7f7f7f7f)
		if zMask == 0 {
			r.buf |= (w &^ 0xff) >> r.nbits
			r.nbits += 56
			r.advance(7)
			return nil
		}
		k := (bits.LeadingZeros64(zMask) >> 3) + 1
		bitsAdd := uint8(k << 3)
		keepMask := ^uint64(0) << (64 - bitsAdd)
		r.buf |= (w & keepMask) >> r.nbits
		r.nbits += bitsAdd
		r.lastFF = true
		r.advance(k)
		return nil
	}
	limit := min(len(slice), int((64-r.nbits)>>3))
	loaded := 0
	for loaded < limit {
		v := slice[loaded]
		r.buf |= uint64(v) << (56 - r.nbits)
		r.nbits += 8
		loaded++
		if v == 255 {
			r.lastFF = true
			break
		}
	}
	r.advance(loaded)
	return nil
}

// bits 按指定位数读取无符号整数
// 入参: count 位数
// 返回: uint64 数值, error 错误信息
func (r *packetBits) bits(count int) (uint64, error) {
	if count < 0 || count > 64 {
		return 0, FormatError("packet field width")
	}
	if count == 0 {
		return 0, nil
	}
	if count <= int(r.nbits) {
		v := r.buf >> (64 - uint(count))
		r.buf <<= uint(count)
		r.nbits -= uint8(count)
		return v, nil
	}
	var value uint64
	rem := count
	for rem > 0 {
		if r.nbits == 0 {
			if err := r.refill(); err != nil {
				return 0, err
			}
		}
		take := min(rem, int(r.nbits))
		value = (value << uint(take)) | (r.buf >> (64 - uint(take)))
		r.buf <<= uint(take)
		r.nbits -= uint8(take)
		rem -= take
	}
	return value, nil
}

// readUnaryOnes 读取连续1位直至遇到0位，返回1位个数
// 入参: ctx 上下文, limit 上限
// 返回: int 连续1位个数, error 错误信息
func (r *packetBits) readUnaryOnes(ctx context.Context, limit int) (int, error) {
	total := 0
	for {
		if total&63 == 63 {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
		}
		if r.nbits == 0 {
			if err := r.refill(); err != nil {
				return 0, err
			}
		}
		ones := bits.LeadingZeros64(^r.buf)
		if ones < int(r.nbits) {
			if ones > limit-total {
				return 0, FormatError("packet codeword length overflow")
			}
			shift := uint(ones + 1)
			r.buf <<= shift
			r.nbits -= uint8(shift)
			return total + ones, nil
		}
		avail := int(r.nbits)
		if avail > limit-total {
			return 0, FormatError("packet codeword length overflow")
		}
		total += avail
		r.buf = 0
		r.nbits = 0
	}
}

// align 跳过数据包头的剩余填充位，精确退回未消费整字节并处理末尾0xFF填充字节
// 返回: error 错误信息
func (r *packetBits) align() error {
	unread := int(r.nbits >> 3)
	if unread > 0 {
		r.rewind(unread)
		r.buf = 0
		r.nbits = 0
		r.lastFF = false
		return nil
	}
	r.buf = 0
	r.nbits = 0
	if r.lastFF {
		r.lastFF = false
		value, err := r.readByteRaw()
		if err != nil {
			return err
		}
		if value&128 != 0 {
			return FormatError("packet header terminal stuffed bit")
		}
	}
	return nil
}

// bit 写入一个数据位
// 入参: value 数据位
func (w *packetWriter) bit(value uint8) {
	capacity := uint8(8)
	if w.length > 0 && w.last == 255 {
		capacity = 7
	}
	w.current |= (value & 1) << (capacity - w.used - 1)
	w.used++
	if w.used == capacity {
		w.appendByte(w.current)
		w.current, w.used = 0, 0
	}
}

// appendByte 追加包头字节并更新位填充状态，长度统计模式下不保存数据
// 入参: value 字节
func (w *packetWriter) appendByte(value byte) {
	if !w.countOnly {
		w.data = append(w.data, value)
	}
	w.last = value
	w.length++
}

// bits 从高位到低位写入数值的指定低位
// 入参: value 数值, count 位数
// 返回: error 错误信息
func (w *packetWriter) bits(value uint64, count int) error {
	if count < 0 || count > 64 {
		return FormatError("packet field width")
	}
	for i := count - 1; i >= 0; i-- {
		w.bit(uint8(value >> i))
	}
	return nil
}

// align 补齐数据包头的填充位，避免末字节为0xFF
func (w *packetWriter) align() {
	if w.used > 0 {
		w.appendByte(w.current)
		w.current, w.used = 0, 0
	}
	if w.length > 0 && w.last == 255 {
		w.appendByte(0)
	}
}

// readPassCount 读取当前数据包中码块新增的编码遍数
// 返回: int 编码遍数, error 错误信息
func (r *packetBits) readPassCount() (int, error) {
	if r.nbits == 0 {
		if err := r.refill(); err != nil {
			return 0, err
		}
	}
	if int64(r.buf) >= 0 {
		r.buf <<= 1
		r.nbits--
		return 1, nil
	}
	r.buf <<= 1
	r.nbits--
	if r.nbits == 0 {
		if err := r.refill(); err != nil {
			return 0, err
		}
	}
	if int64(r.buf) >= 0 {
		r.buf <<= 1
		r.nbits--
		return 2, nil
	}
	r.buf <<= 1
	r.nbits--
	value, err := r.bits(2)
	if err != nil {
		return 0, err
	}
	if value < 3 {
		return 3 + int(value), nil
	}
	value, err = r.bits(5)
	if err != nil {
		return 0, err
	}
	if value < 31 {
		return 6 + int(value), nil
	}
	value, err = r.bits(7)
	return 37 + int(value), err
}

// writePassCount 写入当前数据包中码块新增的编码遍数
// 入参: count 编码遍数
// 返回: error 错误信息
func (w *packetWriter) writePassCount(count int) error {
	switch {
	case count == 1:
		return w.bits(0, 1)
	case count == 2:
		return w.bits(2, 2)
	case count >= 3 && count <= 5:
		return w.bits(uint64(12+count-3), 4)
	case count >= 6 && count <= 36:
		return w.bits(uint64(480+count-6), 9)
	case count >= 37 && count <= 164:
		return w.bits(uint64(65408+count-37), 16)
	default:
		return FormatError("packet coding pass count")
	}
}

// write 写入前后检查取消，保留原始写入错误
// 入参: data 数据
// 返回: error 错误信息
func (w *codestreamWriter) write(data []byte) error {
	if err := w.ctx.Err(); err != nil {
		return err
	}
	n, err := w.w.Write(data)
	if err != nil {
		return err
	}
	if n != len(data) {
		return io.ErrShortWrite
	}
	w.written += uint64(n)
	return w.ctx.Err()
}

// marker 写入独立标记或带长度的标记段
// 入参: code 标记代码, data 参数，nil表示独立标记
// 返回: error 错误信息
func (w *codestreamWriter) marker(code uint16, data []byte) error {
	if len(data) <= len(w.markerBuffer)-4 {
		return w.shortMarker(code, data)
	}
	if len(data) > 65533 {
		return FormatError("encoded marker length")
	}
	binary.BigEndian.PutUint16(w.markerBuffer[:2], code)
	binary.BigEndian.PutUint16(w.markerBuffer[2:4], uint16(len(data)+2))
	if err := w.write(w.markerBuffer[:4]); err != nil {
		return err
	}
	return w.write(data)
}

// shortMarker 复用缓冲写入独立标记或参数不超过12字节的标记段
// 入参: code 标记代码, data 参数，nil表示独立标记
// 返回: error 错误信息
func (w *codestreamWriter) shortMarker(code uint16, data []byte) error {
	if len(data) > len(w.markerBuffer)-4 {
		return FormatError("encoded short marker length")
	}
	binary.BigEndian.PutUint16(w.markerBuffer[:2], code)
	length := 2
	if data != nil {
		binary.BigEndian.PutUint16(w.markerBuffer[2:4], uint16(len(data)+2))
		length = 4 + len(data)
		copy(w.markerBuffer[4:length], data)
	}
	return w.write(w.markerBuffer[:length])
}

// header 写入容器头及码流主头
// 入参: plan 编码参数
// 返回: error 错误信息
func (w *codestreamWriter) header(plan encodingPlan) error {
	if plan.format == FormatJP2 {
		if err := w.jp2Header(plan.info, plan.limits, plan.metadata); err != nil {
			return err
		}
	}
	if err := w.marker(markerSOC, nil); err != nil {
		return err
	}
	info := plan.info
	siz := binary.BigEndian.AppendUint16(nil, 0)
	for _, value := range []int{info.Bounds.Max.X, info.Bounds.Max.Y, info.Bounds.Min.X, info.Bounds.Min.Y, plan.tileSize.X, plan.tileSize.Y, plan.tileOrigin.X, plan.tileOrigin.Y} {
		siz = binary.BigEndian.AppendUint32(siz, uint32(value))
	}
	siz = binary.BigEndian.AppendUint16(siz, uint16(len(info.Components)))
	for _, c := range info.Components {
		siz = append(siz, encodedPrecision(c), c.XStep, c.YStep)
	}
	if err := w.marker(markerSIZ, siz); err != nil {
		return err
	}
	if err := w.registration(info, plan.limits); err != nil {
		return err
	}
	return w.codingHeader(plan)
}

// codingHeader 写入默认及分量专用编码参数，供主头和瓦片首个分段共用
// 入参: plan 编码参数
// 返回: error 错误信息
func (w *codestreamWriter) codingHeader(plan encodingPlan) error {
	info := plan.info
	mct := byte(0)
	if plan.mct {
		mct = 1
	}
	cod := []byte{1, byte(plan.progression), byte(plan.layerCount >> 8), byte(plan.layerCount), mct}
	if plan.sop {
		cod[0] |= 2
	}
	if plan.eph {
		cod[0] |= 4
	}
	if err := w.marker(markerCOD, appendCodingStyle(cod, plan.coding)); err != nil {
		return err
	}
	for c := range info.Components {
		coding := plan.componentCoding(c)
		if equalCoding(coding, plan.coding) {
			continue
		}
		data := appendComponentIndex(nil, c, len(info.Components))
		data = append(data, 1)
		if err := w.marker(markerCOC, appendCodingStyle(data, coding)); err != nil {
			return err
		}
	}
	if len(plan.volumes) > 0 {
		if err := w.marker(markerPOC, encodeProgressions(plan.volumes, len(info.Components))); err != nil {
			return err
		}
	}
	quant := encodingQuantization(info.Components[0].Precision, plan.coding)
	if plan.quant != nil {
		quant = *plan.quant
	}
	if err := w.marker(markerQCD, appendQuantization(nil, quant)); err != nil {
		return err
	}
	for c := range info.Components {
		q := plan.componentQuantization(c)
		if equalQuantization(q, quant) {
			continue
		}
		data := appendComponentIndex(nil, c, len(info.Components))
		if err := w.marker(markerQCC, appendQuantization(data, q)); err != nil {
			return err
		}
	}
	return nil
}

// jp2Header 写入JP2文件头，将码流框长度设为零，表示延伸至文件末尾
// 入参: info 图像信息, limits 资源限制, metadata 显式指定的元数据
// 返回: error 错误信息
func (w *codestreamWriter) jp2Header(info Info, limits Limits, metadata []MetadataBox) error {
	if metadata := rasterMetadataSize(info); metadata > min(limits.MaxMemoryBytes/4, (uint64(^uint32(0))-1024)/4) {
		return &LimitError{Resource: "JP2 header memory", Limit: limits.MaxMemoryBytes / 4, Required: metadata}
	}
	bpc := encodedPrecision(info.Components[0])
	for _, c := range info.Components {
		if encodedPrecision(c) != bpc {
			bpc = 255
			break
		}
	}
	ihdr := binary.BigEndian.AppendUint32(nil, uint32(info.Bounds.Dy()))
	ihdr = binary.BigEndian.AppendUint32(ihdr, uint32(info.Bounds.Dx()))
	ihdr = binary.BigEndian.AppendUint16(ihdr, uint16(len(info.Components)))
	ihdr = append(ihdr, bpc, 7, 0, 0)
	for _, box := range metadata {
		if box.Type == "jp2i" {
			ihdr[len(ihdr)-1] = 1
			break
		}
	}
	header := appendBox(nil, "ihdr", ihdr)
	if bpc == 255 {
		data := make([]byte, len(info.Components))
		for i, c := range info.Components {
			data[i] = encodedPrecision(c)
		}
		header = appendBox(header, "bpcc", data)
	}
	color := []byte{1, 0, 0}
	if len(info.ICCProfile) != 0 {
		if _, err := readRestrictedICC(w.ctx, info.ICCProfile); err != nil {
			return err
		}
		color[0] = 2
		color = append(color, info.ICCProfile...)
	} else {
		color = binary.BigEndian.AppendUint32(color, uint32(info.ColorSpace))
	}
	header = appendBox(header, "colr", color)
	header = appendPaletteBoxes(header, info)
	if len(info.Channels) > 0 {
		data := binary.BigEndian.AppendUint16(nil, uint16(len(info.Channels)))
		for _, c := range info.Channels {
			data = binary.BigEndian.AppendUint16(data, c.Index)
			data = binary.BigEndian.AppendUint16(data, uint16(c.Type))
			data = binary.BigEndian.AppendUint16(data, c.Association)
		}
		header = appendBox(header, "cdef", data)
	}
	header, err := appendResolutionBox(header, info)
	if err != nil {
		return err
	}
	if err := w.write([]byte("\x00\x00\x00\x0cjP  \r\n\x87\n")); err != nil {
		return err
	}
	if err := w.write(appendBox(nil, "ftyp", []byte("jp2 \x00\x00\x00\x00jp2 "))); err != nil {
		return err
	}
	if err := w.write(appendBox(nil, "jp2h", header)); err != nil {
		return err
	}
	for _, box := range metadata {
		if err := w.metadataBox(box); err != nil {
			return err
		}
	}
	return w.write([]byte("\x00\x00\x00\x00jp2c"))
}

// acquire 从细粒度阶梯池借用指定长度切片，超上限直接分配
// 入参: n 长度, zero 是否清零
// 返回: []T 切片
func (p *tieredSlicePool[T]) acquire(n int, zero bool) []T {
	if n <= 0 {
		return nil
	}
	idx, capSize := poolBucketIndex(n, p.maxElems)
	if idx >= 0 {
		if raw := p.buckets[idx].Get(); raw != nil {
			box := raw.(*slicePoolBox[T])
			s := box.data[:n]
			box.data = nil
			p.boxes.Put(box)
			if zero {
				clear(s)
			}
			return s
		}
		return make([]T, n, capSize)
	}
	return make([]T, n)
}

// release 将符合细粒度桶容量且未超上限的切片归还分桶池，复用包装结构体避免堆逃逸
// 入参: s 切片
func (p *tieredSlicePool[T]) release(s []T) {
	c := cap(s)
	idx := poolBucketExact(c, p.maxElems)
	if idx < 0 {
		return
	}
	var box *slicePoolBox[T]
	if raw := p.boxes.Get(); raw != nil {
		box = raw.(*slicePoolBox[T])
	} else {
		box = &slicePoolBox[T]{}
	}
	box.data = s[:c]
	p.buckets[idx].Put(box)
}

// add 汇总待解码码块并提前检查输入范围及任务预算
// 入参: source 输入源, block 码块, memory 可用内存
// 返回: uint64 该码块所需内存, error 错误信息
func (w *decodeWork) add(source *inputSource, block *packetBlock, memory uint64) (uint64, error) {
	need, err := packetBlockMemory(source, block, memory)
	if err != nil {
		return 0, err
	}
	n := block.bounds.Dx() * block.bounds.Dy()
	w.count++
	w.samples = min(16384, w.samples+uint64(n))
	w.largest = max(w.largest, need)
	w.blockSize = max(w.blockSize, n)
	return need, nil
}

// addEncode 汇总待编码码块的样本规模与基础内存需求
// 入参: samples 码块样本数, memory 可用内存
// 返回: uint64 该码块所需内存, error 错误信息
func (w *decodeWork) addEncode(samples int, memory uint64) (uint64, error) {
	need, err := checkedProduct("code-block memory", uint64(samples), 11, memory)
	if err != nil {
		return 0, err
	}
	need, err = checkTotal("code-block memory", need, 512, memory)
	if err != nil {
		return 0, err
	}
	w.count++
	w.samples = min(16384, w.samples+uint64(samples))
	w.largest = max(w.largest, need)
	w.blockSize = max(w.blockSize, samples)
	return need, nil
}

// workers 根据计算量、GOMAXPROCS和可用内存确定并发上限，保证无锁并发总内存不超预算
// 入参: requested 请求并发上限，零值自动选择, memory 可用内存
// 返回: int 实际并发上限
func (w decodeWork) workers(requested int, memory uint64) int {
	if requested == 1 || w.count < 2 || w.samples < 16384 || memory <= w.largest || memory-w.largest <= decodePoolMemory {
		return 1
	}
	maximum := resolveWorkers(requested)
	limitByTask := (memory - decodePoolMemory) / (w.largest + decodeWorkerMemory)
	return max(1, min(maximum, w.count, int(min(uint64(maximum), limitByTask))))
}

// runTasksWithPool 优先复用持久化工作池及其专属缓冲执行平坦索引码块任务，消除重复创建Goroutine
// 入参: ctx Context, pool 持久化工作池，可为nil, workers 并发上限, memory 可用内存, run 按索引执行任务的函数
// 返回: error 取消或任务执行错误
func (w decodeWork) runTasksWithPool(ctx context.Context, pool *waveletPool, workers int, memory uint64, run func(context.Context, int, *blockScratch, bool) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if w.count == 0 {
		return nil
	}
	workers = w.workers(workers, memory)
	available := memory
	if workers > 1 {
		available -= decodePoolMemory + uint64(workers)*decodeWorkerMemory
	}
	blockSize := 0
	perWorker := available / uint64(workers)
	if w.blockSize > 0 && w.blockSize <= 4096 && perWorker >= w.largest && uint64(w.blockSize)*11 <= perWorker-w.largest {
		blockSize = w.blockSize
	}
	reuseBlock := blockSize > 0
	if workers == 1 {
		var scratch *blockScratch
		if pool != nil {
			scratch = pool.scratchFor(0, blockSize)
		} else {
			scratch = acquireBlockScratch(blockSize)
			defer releaseBlockScratch(scratch)
		}
		for idx := 0; idx < w.count; idx++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := run(ctx, idx, scratch, reuseBlock); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	if pool != nil && pool.capacity() >= 2 {
		count := w.count
		var next atomic.Int64
		return pool.dispatchWorkers(ctx, min(workers, pool.capacity()), func(wctx context.Context, id int) error {
			scratch := pool.scratchFor(id, blockSize)
			for {
				idx := int(next.Add(1) - 1)
				if idx >= count {
					return nil
				}
				if err := wctx.Err(); err != nil {
					next.Add(int64(count))
					return err
				}
				if err := run(wctx, idx, scratch, reuseBlock); err != nil {
					next.Add(int64(count))
					return err
				}
			}
		})
	}
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	var next atomic.Int64
	var mu sync.Mutex
	var firstErr error
	var panicValue any
	var panicked bool
	var wg sync.WaitGroup
	count := w.count
	workerLoop := func() {
		scratch := acquireBlockScratch(blockSize)
		defer releaseBlockScratch(scratch)
		finished := false
		defer func() {
			if !finished {
				value := recover()
				mu.Lock()
				if !panicked {
					panicked, panicValue = true, value
					cancel()
				}
				mu.Unlock()
				next.Add(int64(count))
			}
		}()
		for {
			idx := int(next.Add(1) - 1)
			if idx >= count {
				break
			}
			if err := child.Err(); err != nil {
				next.Add(int64(count))
				break
			}
			if err := run(child, idx, scratch, reuseBlock); err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
					cancel()
				}
				mu.Unlock()
				next.Add(int64(count))
				break
			}
		}
		finished = true
	}
	wg.Add(workers - 1)
	for range workers - 1 {
		go func() {
			defer wg.Done()
			workerLoop()
		}()
	}
	workerLoop()
	wg.Wait()
	if panicked {
		panic(panicValue)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return firstErr
}
