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
	"math/bits"
	"sync"
	"unsafe"
)

// 小波与重建切片分桶池的2的幂移位边界及总桶数
const (
	poolMinShift = 10
	poolMaxShift = 23
	poolBuckets  = poolMaxShift - poolMinShift + 1
)

// blockScratch 保存单个工作Goroutine复用的码块缓冲与码字切片
type blockScratch struct {
	block       *codeBlock
	codewordBuf []byte
	segmentsBuf []blockSegment
}

// 分桶切片池与工作缓冲池，复用高频临时内存以降低GC压力
var (
	int32SlicePools   [poolBuckets]sync.Pool
	int64SlicePools   [poolBuckets]sync.Pool
	float64SlicePools [poolBuckets]sync.Pool
	blockScratchPool  sync.Pool
)

// sampleElemBytes 返回样本类型的单元素字节数
// 返回: uint64 字节数
func sampleElemBytes[T waveletSample]() uint64 {
	var zero T
	return uint64(unsafe.Sizeof(zero))
}

// poolBucketIndex 计算切片长度对应的分桶索引与对齐容量
// 入参: n 所需元素数
// 返回: int 分桶索引，不支持池化时返回-1, int 桶容量
func poolBucketIndex(n int) (int, int) {
	if n <= 0 {
		return -1, 0
	}
	shift := bits.Len(uint(n - 1))
	if shift < poolMinShift {
		shift = poolMinShift
	}
	if shift > poolMaxShift {
		return -1, 0
	}
	return shift - poolMinShift, 1 << shift
}

// acquireInt32Slice 从有界分桶池借用指定长度的int32切片
// 入参: n 长度, zero 是否清零
// 返回: []int32 切片
func acquireInt32Slice(n int, zero bool) []int32 {
	if n <= 0 {
		return nil
	}
	idx, capSize := poolBucketIndex(n)
	if idx >= 0 {
		if raw := int32SlicePools[idx].Get(); raw != nil {
			s := (*raw.(*[]int32))[:n]
			if zero {
				clear(s)
			}
			return s
		}
		return make([]int32, n, capSize)
	}
	return make([]int32, n)
}

// releaseInt32Slice 将符合容量范围的int32切片归还分桶池
// 入参: s 切片
func releaseInt32Slice(s []int32) {
	c := cap(s)
	if c < 1<<poolMinShift || c > 1<<poolMaxShift || c&(c-1) != 0 {
		return
	}
	idx := bits.Len(uint(c-1)) - poolMinShift
	full := s[:c]
	int32SlicePools[idx].Put(&full)
}

// acquireInt64Slice 从有界分桶池借用指定长度的int64切片
// 入参: n 长度, zero 是否清零
// 返回: []int64 切片
func acquireInt64Slice(n int, zero bool) []int64 {
	if n <= 0 {
		return nil
	}
	idx, capSize := poolBucketIndex(n)
	if idx >= 0 && capSize <= 1<<22 {
		if raw := int64SlicePools[idx].Get(); raw != nil {
			s := (*raw.(*[]int64))[:n]
			if zero {
				clear(s)
			}
			return s
		}
		return make([]int64, n, capSize)
	}
	return make([]int64, n)
}

// releaseInt64Slice 将符合容量范围的int64切片归还分桶池
// 入参: s 切片
func releaseInt64Slice(s []int64) {
	c := cap(s)
	if c < 1<<poolMinShift || c > 1<<22 || c&(c-1) != 0 {
		return
	}
	idx := bits.Len(uint(c-1)) - poolMinShift
	full := s[:c]
	int64SlicePools[idx].Put(&full)
}

// acquireFloat64Slice 从有界分桶池借用指定长度的float64切片
// 入参: n 长度, zero 是否清零
// 返回: []float64 切片
func acquireFloat64Slice(n int, zero bool) []float64 {
	if n <= 0 {
		return nil
	}
	idx, capSize := poolBucketIndex(n)
	if idx >= 0 && capSize <= 1<<22 {
		if raw := float64SlicePools[idx].Get(); raw != nil {
			s := (*raw.(*[]float64))[:n]
			if zero {
				clear(s)
			}
			return s
		}
		return make([]float64, n, capSize)
	}
	return make([]float64, n)
}

// releaseFloat64Slice 将符合容量范围的float64切片归还分桶池
// 入参: s 切片
func releaseFloat64Slice(s []float64) {
	c := cap(s)
	if c < 1<<poolMinShift || c > 1<<22 || c&(c-1) != 0 {
		return
	}
	idx := bits.Len(uint(c-1)) - poolMinShift
	full := s[:c]
	float64SlicePools[idx].Put(&full)
}

// acquireWaveletWork 从有界分桶池借用小波临时工作缓冲
// 入参: n 长度
// 返回: []T 工作缓冲
func acquireWaveletWork[T waveletSample](n int) []T {
	var zero T
	switch any(zero).(type) {
	case int32:
		return any(acquireInt32Slice(n, false)).([]T)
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
	case []int64:
		releaseInt64Slice(v)
	case []float64:
		releaseFloat64Slice(v)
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
			s.block = newBlockBuffer(4096)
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
	if s.block != nil {
		if cap(s.block.mag32) != 4096 {
			s.block = nil
		} else if cap(s.block.magnitude) > 4096 {
			s.block.magnitude = nil
		}
	}
	blockScratchPool.Put(s)
}
