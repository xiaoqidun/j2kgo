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
	"image"
	"runtime"
	"sync"
	"sync/atomic"
)

// 并行解码的调度器和单个工作Goroutine预留内存，单位为字节
const (
	decodePoolMemory   = 1024
	decodeWorkerMemory = 256
)

// blockTask 保存单个待解码码块的平坦任务参数，避免每码块分配闭包
type blockTask struct {
	block        *packetBlock
	bandBounds   image.Rectangle
	intersection image.Rectangle
	xOffset      int
	yOffset      int
	orientation  bandOrientation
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

// runTasks 通过atomic.Int64无锁领取并并发执行平坦索引任务，每个工作Goroutine复用专属缓冲
// 工作Goroutine的panic在全部工作Goroutine退出后由调用Goroutine重新触发
// 入参: ctx Context, workers 并发上限, memory 可用内存, run 按索引执行任务的函数
// 返回: error 取消或任务执行错误
func (w decodeWork) runTasks(ctx context.Context, workers int, memory uint64, run func(context.Context, int, *blockScratch, bool) error) error {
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
		scratch := acquireBlockScratch(blockSize)
		defer releaseBlockScratch(scratch)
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
