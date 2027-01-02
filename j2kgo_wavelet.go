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
	"image"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// 不可逆9/7小波的提升系数、归一化系数及其倒数
const (
	liftAlpha    = -1.586134342059924
	liftBeta     = -0.052980118572961
	liftGamma    = 0.882911075530934
	liftDelta    = 0.443506852043971
	liftScale    = 1.230174104914001
	invLiftScale = 1.0 / liftScale
)

// 小波垂直列分块最大宽度及启用并行的最小样本数
const (
	waveletColStrip        = 64
	waveletParallelSamples = 16384
)

// 分量变换并行阈值、块大小、IEEE-754非有限值指数掩码及共享小波工作池空闲回收时长
const (
	colorParallelSamples   = 65536
	colorChunkSamples      = 4096
	float64ExpMask         = 0x7ff0000000000000
	waveletPoolIdleTimeout = 15 * time.Millisecond
)

// sharedWaveletPools 保存进程级惰性复用的小波工作池缓存
var sharedWaveletPools sharedWaveletPoolCache

// waveletSample 小波变换样本类型
type waveletSample interface {
	int32 | int64 | float32 | float64
}

// waveletPhaseTask 描述持久化小波工作Goroutine单阶段执行的上下文与区间
type waveletPhaseTask struct {
	ctx   context.Context
	fn    func(context.Context, int, int, int) error
	start int
	end   int
}

// waveletPool 复用单一持久化工作Goroutine组跨瓦片与分量执行小波、颜色变换与T1码块任务
type waveletPool struct {
	ch            []chan waveletPhaseTask
	scratches     []*blockScratch
	wg            sync.WaitGroup
	done          sync.WaitGroup
	mu            sync.Mutex
	cancel        context.CancelFunc
	firstErr      error
	panicked      bool
	panicValue    any
	idleTimer     *time.Timer
	idleGen       uint64
	taskNext      atomic.Int64
	taskCount     int
	taskBlockSize int
	taskReuse     bool
	taskRun       func(context.Context, int, *blockScratch, bool) error
	taskLoopFn    func(context.Context, int, int, int) error
}

// sharedWaveletPoolCache 管理进程级惰性复用的有界小波工作池集合
type sharedWaveletPoolCache struct {
	mu          sync.Mutex
	pools       []*waveletPool
	idleWorkers int
}

// acquireWaveletPool 从进程级惰性共享池借用持久化工作池，并发不足2时返回nil
// 入参: workers 总并发数（含调用Goroutine）
// 返回: *waveletPool 持久化工作池
func acquireWaveletPool(workers int) *waveletPool {
	if workers <= 1 {
		return nil
	}
	sharedWaveletPools.mu.Lock()
	best := -1
	for i, p := range sharedWaveletPools.pools {
		if len(p.ch)+1 >= workers {
			if best < 0 || len(p.ch) < len(sharedWaveletPools.pools[best].ch) {
				best = i
			}
		}
	}
	if best < 0 && len(sharedWaveletPools.pools) > 0 {
		best = len(sharedWaveletPools.pools) - 1
	}
	if best >= 0 {
		p := sharedWaveletPools.pools[best]
		last := len(sharedWaveletPools.pools) - 1
		sharedWaveletPools.pools[best] = sharedWaveletPools.pools[last]
		sharedWaveletPools.pools[last] = nil
		sharedWaveletPools.pools = sharedWaveletPools.pools[:last]
		sharedWaveletPools.idleWorkers -= len(p.ch)
		p.idleGen++
		if p.idleTimer != nil {
			p.idleTimer.Stop()
			p.idleTimer = nil
		}
		sharedWaveletPools.mu.Unlock()
		p.grow(workers)
		return p
	}
	sharedWaveletPools.mu.Unlock()
	return newWaveletPool(workers)
}

// evictIdleWaveletPool 在空闲超时后从进程级共享池摘除未复用工作池并关闭其工作Goroutine与槽位缓冲
// 入参: target 待回收工作池, gen 归还时记录的空闲代次
func evictIdleWaveletPool(target *waveletPool, gen uint64) {
	sharedWaveletPools.mu.Lock()
	if target.idleGen != gen {
		sharedWaveletPools.mu.Unlock()
		return
	}
	idx := -1
	for i, p := range sharedWaveletPools.pools {
		if p == target {
			idx = i
			break
		}
	}
	if idx < 0 {
		sharedWaveletPools.mu.Unlock()
		return
	}
	last := len(sharedWaveletPools.pools) - 1
	sharedWaveletPools.pools[idx] = sharedWaveletPools.pools[last]
	sharedWaveletPools.pools[last] = nil
	sharedWaveletPools.pools = sharedWaveletPools.pools[:last]
	sharedWaveletPools.idleWorkers -= len(target.ch)
	target.idleGen++
	target.idleTimer = nil
	sharedWaveletPools.mu.Unlock()
	target.close()
}

// releaseWaveletPool 裁剪超限临时缓冲后将工作池归还进程级共享池，超出空闲上限或空闲超时后自动关闭回收
// 入参: p 持久化工作池
func releaseWaveletPool(p *waveletPool) {
	if p == nil {
		return
	}
	p.trimScratches()
	maxIdle := max(4, runtime.GOMAXPROCS(0)*2)
	sharedWaveletPools.mu.Lock()
	if sharedWaveletPools.idleWorkers+len(p.ch) <= maxIdle {
		p.idleGen++
		gen := p.idleGen
		if p.idleTimer != nil {
			p.idleTimer.Stop()
		}
		p.idleTimer = time.AfterFunc(waveletPoolIdleTimeout, func() {
			evictIdleWaveletPool(p, gen)
		})
		sharedWaveletPools.pools = append(sharedWaveletPools.pools, p)
		sharedWaveletPools.idleWorkers += len(p.ch)
		sharedWaveletPools.mu.Unlock()
		return
	}
	sharedWaveletPools.mu.Unlock()
	p.close()
}

// newWaveletPool 启动固定数量的持久化工作Goroutine，并发不足2时返回nil
// 入参: workers 总并发数（含调用Goroutine）
// 返回: *waveletPool 持久化工作池
func newWaveletPool(workers int) *waveletPool {
	if workers <= 1 {
		return nil
	}
	p := &waveletPool{
		ch:        make([]chan waveletPhaseTask, workers-1),
		scratches: make([]*blockScratch, workers),
	}
	p.taskLoopFn = p.runTasksLoop
	for i := range p.ch {
		ch := make(chan waveletPhaseTask, 1)
		p.ch[i] = ch
		id := i + 1
		p.done.Add(1)
		go func() {
			defer p.done.Done()
			for task := range ch {
				p.runWorkerTask(id, task)
			}
		}()
	}
	return p
}

// wavelet53Inverse 执行单轴5/3融合提升逆变换，保留交错顺序
// 入参: values 样本, origin 轴起点
func wavelet53Inverse[T int32 | int64](values []T, origin int) {
	wavelet53InverseInto(values, values, origin)
}

// wavelet53InverseInto 执行单轴5/3融合提升逆变换并写入目标缓冲，支持原位或异地输出
// 入参: dst 输出样本, src 输入交错样本, origin 轴起点
func wavelet53InverseInto[T int32 | int64](dst, src []T, origin int) {
	n := len(src)
	if n < 2 {
		if n == 1 {
			v := src[0]
			if origin&1 != 0 {
				v >>= 1
			}
			dst[0] = v
		}
		return
	}
	last := n - 1
	_ = src[last]
	_ = dst[last]
	if origin&1 == 0 {
		ePrev := src[0] - ((src[1] + src[1] + 2) >> 2)
		dst[0] = ePrev
		for i := 2; i < last; i += 2 {
			o := src[i-1]
			eCur := src[i] - ((o + src[i+1] + 2) >> 2)
			dst[i] = eCur
			dst[i-1] = o + ((ePrev + eCur) >> 1)
			ePrev = eCur
		}
		if last&1 == 0 {
			o := src[last-1]
			eCur := src[last] - ((o + o + 2) >> 2)
			dst[last] = eCur
			dst[last-1] = o + ((ePrev + eCur) >> 1)
		} else {
			dst[last] = src[last] + ((ePrev + ePrev) >> 1)
		}
		return
	}
	if last == 1 {
		o0 := src[1] - ((src[0] + src[0] + 2) >> 2)
		dst[1] = o0
		dst[0] = src[0] + ((o0 + o0) >> 1)
		return
	}
	oPrev := src[1] - ((src[0] + src[2] + 2) >> 2)
	dst[1] = oPrev
	dst[0] = src[0] + ((oPrev + oPrev) >> 1)
	for i := 3; i < last; i += 2 {
		e := src[i-1]
		oCur := src[i] - ((e + src[i+1] + 2) >> 2)
		dst[i] = oCur
		dst[i-1] = e + ((oPrev + oCur) >> 1)
		oPrev = oCur
	}
	if last&1 == 1 {
		e := src[last-1]
		oCur := src[last] - ((e + e + 2) >> 2)
		dst[last] = oCur
		dst[last-1] = e + ((oPrev + oCur) >> 1)
	} else {
		dst[last] = src[last] + ((oPrev + oPrev) >> 1)
	}
}

// wavelet53Forward 执行单轴5/3融合提升正变换，保留交错顺序
// 入参: values 样本, origin 轴起点
func wavelet53Forward[T int32 | int64](values []T, origin int) {
	wavelet53ForwardInto(values, values, origin)
}

// wavelet53ForwardInto 执行单轴5/3融合提升正变换并写入目标缓冲，支持原位或异地输出
// 入参: dst 输出交错样本, src 输入样本, origin 轴起点
func wavelet53ForwardInto[T int32 | int64](dst, src []T, origin int) {
	n := len(src)
	if n < 2 {
		if n == 1 {
			v := src[0]
			if origin&1 != 0 {
				v <<= 1
			}
			dst[0] = v
		}
		return
	}
	last := n - 1
	_ = src[last]
	_ = dst[last]
	if origin&1 != 0 {
		ePrev := src[0] - ((src[1] + src[1]) >> 1)
		dst[0] = ePrev
		for i := 2; i < last; i += 2 {
			o := src[i-1]
			eCur := src[i] - ((o + src[i+1]) >> 1)
			dst[i] = eCur
			dst[i-1] = o + ((ePrev + eCur + 2) >> 2)
			ePrev = eCur
		}
		if last&1 == 0 {
			o := src[last-1]
			eCur := src[last] - ((o + o) >> 1)
			dst[last] = eCur
			dst[last-1] = o + ((ePrev + eCur + 2) >> 2)
		} else {
			dst[last] = src[last] + ((ePrev + ePrev + 2) >> 2)
		}
		return
	}
	if last == 1 {
		o0 := src[1] - ((src[0] + src[0]) >> 1)
		dst[1] = o0
		dst[0] = src[0] + ((o0 + o0 + 2) >> 2)
		return
	}
	oPrev := src[1] - ((src[0] + src[2]) >> 1)
	dst[1] = oPrev
	dst[0] = src[0] + ((oPrev + oPrev + 2) >> 2)
	for i := 3; i < last; i += 2 {
		e := src[i-1]
		oCur := src[i] - ((e + src[i+1]) >> 1)
		dst[i] = oCur
		dst[i-1] = e + ((oPrev + oCur + 2) >> 2)
		oPrev = oCur
	}
	if last&1 == 1 {
		e := src[last-1]
		oCur := src[last] - ((e + e) >> 1)
		dst[last] = oCur
		dst[last-1] = e + ((oPrev + oCur + 2) >> 2)
	} else {
		dst[last] = src[last] + ((oPrev + oPrev + 2) >> 2)
	}
}

// wavelet97Inverse 执行单轴9/7融合提升逆变换，保留交错顺序
// 入参: values 样本, origin 轴起点
func wavelet97Inverse(values []float64, origin int) {
	n := len(values)
	if n < 2 {
		if n == 1 && origin&1 != 0 {
			values[0] *= 0.5
		}
		return
	}
	even := origin & 1
	_ = values[n-1]
	if even == 0 {
		for i := 0; i < n-1; i += 2 {
			values[i] *= liftScale
			values[i+1] *= invLiftScale
		}
		if n&1 != 0 {
			values[n-1] *= liftScale
		}
	} else {
		for i := 0; i < n-1; i += 2 {
			values[i] *= invLiftScale
			values[i+1] *= liftScale
		}
		if n&1 != 0 {
			values[n-1] *= invLiftScale
		}
	}
	lift97PairInto(values, values, even, -liftDelta, -liftGamma)
	lift97PairInto(values, values, even, -liftBeta, -liftAlpha)
}

// wavelet97Forward 执行单轴9/7融合提升正变换，保留交错顺序
// 入参: values 样本, origin 轴起点
func wavelet97Forward(values []float64, origin int) {
	n := len(values)
	if n < 2 {
		if n == 1 && origin&1 != 0 {
			values[0] *= 2
		}
		return
	}
	even := origin & 1
	odd := 1 - even
	lift97PairInto(values, values, odd, liftAlpha, liftBeta)
	lift97PairInto(values, values, odd, liftGamma, liftDelta)
	_ = values[n-1]
	if even == 0 {
		for i := 0; i < n-1; i += 2 {
			values[i] *= invLiftScale
			values[i+1] *= liftScale
		}
		if n&1 != 0 {
			values[n-1] *= invLiftScale
		}
		return
	}
	for i := 0; i < n-1; i += 2 {
		values[i] *= liftScale
		values[i+1] *= invLiftScale
	}
	if n&1 != 0 {
		values[n-1] *= liftScale
	}
}

// lift97PairInto 单遍融合连续两轮9/7浮点提升并写入目标缓冲，支持原位或异地输出
// 入参: dst 输出缓冲, src 输入样本, parityFirst 首轮提升下标奇偶性, f1 首轮提升系数, f2 次轮提升系数
func lift97PairInto(dst, src []float64, parityFirst int, f1, f2 float64) {
	last := len(src) - 1
	_ = src[last]
	_ = dst[last]
	if parityFirst == 0 {
		ePrev := src[0] + f1*(src[1]+src[1])
		dst[0] = ePrev
		for i := 2; i < last; i += 2 {
			o := src[i-1]
			eCur := src[i] + f1*(o+src[i+1])
			dst[i] = eCur
			dst[i-1] = o + f2*(ePrev+eCur)
			ePrev = eCur
		}
		if last&1 == 0 {
			o := src[last-1]
			eCur := src[last] + f1*(o+o)
			dst[last] = eCur
			dst[last-1] = o + f2*(ePrev+eCur)
		} else {
			dst[last] = src[last] + f2*(ePrev+ePrev)
		}
		return
	}
	if last == 1 {
		o0 := src[1] + f1*(src[0]+src[0])
		dst[1] = o0
		dst[0] = src[0] + f2*(o0+o0)
		return
	}
	oPrev := src[1] + f1*(src[0]+src[2])
	dst[1] = oPrev
	dst[0] = src[0] + f2*(oPrev+oPrev)
	for i := 3; i < last; i += 2 {
		e := src[i-1]
		oCur := src[i] + f1*(e+src[i+1])
		dst[i] = oCur
		dst[i-1] = e + f2*(oPrev+oCur)
		oPrev = oCur
	}
	if last&1 == 1 {
		e := src[last-1]
		oCur := src[last] + f1*(e+e)
		dst[last] = oCur
		dst[last-1] = e + f2*(oPrev+oCur)
	} else {
		dst[last] = src[last] + f2*(oPrev+oPrev)
	}
}

// wavelet97InverseF32 执行单轴float32 9/7融合提升逆变换，显式禁止FMA保证跨架构一致
// 入参: values 样本, origin 轴起点
func wavelet97InverseF32(values []float32, origin int) {
	n := len(values)
	if n < 2 {
		if n == 1 && origin&1 != 0 {
			values[0] *= 0.5
		}
		return
	}
	even := origin & 1
	_ = values[n-1]
	if even == 0 {
		for i := 0; i < n-1; i += 2 {
			values[i] *= liftScale32
			values[i+1] *= invLiftScale32
		}
		if n&1 != 0 {
			values[n-1] *= liftScale32
		}
	} else {
		for i := 0; i < n-1; i += 2 {
			values[i] *= invLiftScale32
			values[i+1] *= liftScale32
		}
		if n&1 != 0 {
			values[n-1] *= invLiftScale32
		}
	}
	lift97PairIntoF32(values, values, even, -liftDelta32, -liftGamma32)
	lift97PairIntoF32(values, values, even, -liftBeta32, -liftAlpha32)
}

// wavelet97ForwardF32 执行单轴float32 9/7融合提升正变换，显式禁止FMA保证跨架构一致
// 入参: values 样本, origin 轴起点
func wavelet97ForwardF32(values []float32, origin int) {
	n := len(values)
	if n < 2 {
		if n == 1 && origin&1 != 0 {
			values[0] *= 2
		}
		return
	}
	even := origin & 1
	odd := 1 - even
	lift97PairIntoF32(values, values, odd, liftAlpha32, liftBeta32)
	lift97PairIntoF32(values, values, odd, liftGamma32, liftDelta32)
	_ = values[n-1]
	if even == 0 {
		for i := 0; i < n-1; i += 2 {
			values[i] *= invLiftScale32
			values[i+1] *= liftScale32
		}
		if n&1 != 0 {
			values[n-1] *= invLiftScale32
		}
		return
	}
	for i := 0; i < n-1; i += 2 {
		values[i] *= liftScale32
		values[i+1] *= invLiftScale32
	}
	if n&1 != 0 {
		values[n-1] *= liftScale32
	}
}

// lift97PairIntoF32 单遍融合连续两轮float32 9/7提升并写入目标缓冲，支持原位或异地输出
// 入参: dst 输出缓冲, src 输入样本, parityFirst 首轮提升下标奇偶性, f1 首轮提升系数, f2 次轮提升系数
func lift97PairIntoF32(dst, src []float32, parityFirst int, f1, f2 float32) {
	last := len(src) - 1
	_ = src[last]
	_ = dst[last]
	if parityFirst == 0 {
		ePrev := src[0] + float32(f1*(src[1]+src[1]))
		dst[0] = ePrev
		for i := 2; i < last; i += 2 {
			o := src[i-1]
			eCur := src[i] + float32(f1*(o+src[i+1]))
			dst[i] = eCur
			dst[i-1] = o + float32(f2*(ePrev+eCur))
			ePrev = eCur
		}
		if last&1 == 0 {
			o := src[last-1]
			eCur := src[last] + float32(f1*(o+o))
			dst[last] = eCur
			dst[last-1] = o + float32(f2*(ePrev+eCur))
		} else {
			dst[last] = src[last] + float32(f2*(ePrev+ePrev))
		}
		return
	}
	if last == 1 {
		o0 := src[1] + float32(f1*(src[0]+src[0]))
		dst[1] = o0
		dst[0] = src[0] + float32(f2*(o0+o0))
		return
	}
	oPrev := src[1] + float32(f1*(src[0]+src[2]))
	dst[1] = oPrev
	dst[0] = src[0] + float32(f2*(oPrev+oPrev))
	for i := 3; i < last; i += 2 {
		e := src[i-1]
		oCur := src[i] + float32(f1*(e+src[i+1]))
		dst[i] = oCur
		dst[i-1] = e + float32(f2*(oPrev+oCur))
		oPrev = oCur
	}
	if last&1 == 1 {
		e := src[last-1]
		oCur := src[last] + float32(f1*(e+e))
		dst[last] = oCur
		dst[last-1] = e + float32(f2*(oPrev+oCur))
	} else {
		dst[last] = src[last] + float32(f2*(oPrev+oPrev))
	}
}

// waveletUnpackScale97F32 单遍完成float32 9/7逆变换的解交错与归一化缩放
// 入参: dst 缩放后的交错输出缓冲, src 分区输入样本, origin 轴起点
func waveletUnpackScale97F32(dst, src []float32, origin int) {
	n := len(src)
	if n == 0 {
		return
	}
	even := origin & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	lo, hi := src[:lowCount], src[lowCount:]
	_ = dst[n-1]
	if even == 0 {
		if highCount > 0 {
			_ = lo[highCount-1]
			_ = hi[highCount-1]
			for j := range highCount {
				dst[2*j] = lo[j] * liftScale32
				dst[2*j+1] = hi[j] * invLiftScale32
			}
		}
		if lowCount > highCount {
			dst[n-1] = lo[highCount] * liftScale32
		}
		return
	}
	if lowCount > 0 {
		_ = lo[lowCount-1]
		_ = hi[lowCount-1]
		for j := range lowCount {
			dst[2*j] = hi[j] * invLiftScale32
			dst[2*j+1] = lo[j] * liftScale32
		}
	}
	if highCount > lowCount {
		dst[n-1] = hi[lowCount] * invLiftScale32
	}
}

// waveletRepackScale97F32 单遍完成float32 9/7正变换的归一化缩放与分区重排
// 入参: dst 分区输出缓冲, src 交错输入样本, origin 轴起点
func waveletRepackScale97F32(dst, src []float32, origin int) {
	n := len(src)
	if n == 0 {
		return
	}
	even := origin & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	lo, hi := dst[:lowCount], dst[lowCount:]
	_ = src[n-1]
	if even == 0 {
		if highCount > 0 {
			_ = lo[highCount-1]
			_ = hi[highCount-1]
			for j := range highCount {
				lo[j] = src[2*j] * invLiftScale32
				hi[j] = src[2*j+1] * liftScale32
			}
		}
		if lowCount > highCount {
			lo[highCount] = src[n-1] * invLiftScale32
		}
		return
	}
	if lowCount > 0 {
		_ = lo[lowCount-1]
		_ = hi[lowCount-1]
		for j := range lowCount {
			hi[j] = src[2*j] * liftScale32
			lo[j] = src[2*j+1] * invLiftScale32
		}
	}
	if highCount > lowCount {
		hi[lowCount] = src[n-1] * liftScale32
	}
}

// liftCols53InverseI32 行主序原地执行int32垂直5/3单趟融合逆提升，通过SIMD按行向量化
// 入参: data 交错行主序样本, stride 行跨度, w 有效列数, h 行数, originY 纵轴起点
func liftCols53InverseI32(data []int32, stride, w, h, originY int) {
	if w == 0 || h == 0 {
		return
	}
	if h == 1 {
		if originY&1 != 0 {
			row := data[:w]
			for x := range row {
				row[x] >>= 1
			}
		}
		return
	}
	last := h - 1
	if originY&1 == 0 {
		simdLift53InvPredictRowI32(data[:w], data[stride:stride+w], data[stride:stride+w])
		for y := 2; y < last; y += 2 {
			rPrev := data[(y-2)*stride : (y-2)*stride+w]
			rOdd := data[(y-1)*stride : (y-1)*stride+w]
			rCur := data[y*stride : y*stride+w]
			rNext := data[(y+1)*stride : (y+1)*stride+w]
			simdLift53InvPredictRowI32(rCur, rOdd, rNext)
			simdLift53InvUpdateRowI32(rOdd, rPrev, rCur)
		}
		if last&1 == 0 {
			rPrev := data[(last-2)*stride : (last-2)*stride+w]
			rOdd := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			simdLift53InvPredictRowI32(rLast, rOdd, rOdd)
			simdLift53InvUpdateRowI32(rOdd, rPrev, rLast)
		} else {
			rPrev := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			simdLift53InvUpdateRowI32(rLast, rPrev, rPrev)
		}
		return
	}
	if last == 1 {
		r0 := data[:w]
		r1 := data[stride : stride+w]
		simdLift53InvPredictRowI32(r1, r0, r0)
		simdLift53InvUpdateRowI32(r0, r1, r1)
		return
	}
	r0 := data[:w]
	r1 := data[stride : stride+w]
	r2 := data[2*stride : 2*stride+w]
	simdLift53InvPredictRowI32(r1, r0, r2)
	simdLift53InvUpdateRowI32(r0, r1, r1)
	for y := 3; y < last; y += 2 {
		rPrev := data[(y-2)*stride : (y-2)*stride+w]
		rEven := data[(y-1)*stride : (y-1)*stride+w]
		rCur := data[y*stride : y*stride+w]
		rNext := data[(y+1)*stride : (y+1)*stride+w]
		simdLift53InvPredictRowI32(rCur, rEven, rNext)
		simdLift53InvUpdateRowI32(rEven, rPrev, rCur)
	}
	if last&1 == 1 {
		rPrev := data[(last-2)*stride : (last-2)*stride+w]
		rEven := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		simdLift53InvPredictRowI32(rLast, rEven, rEven)
		simdLift53InvUpdateRowI32(rEven, rPrev, rLast)
	} else {
		rPrev := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		simdLift53InvUpdateRowI32(rLast, rPrev, rPrev)
	}
}

// liftCols53RowMajorI64 行主序原地执行int64垂直5/3单趟融合提升
// 入参: data 交错行主序样本, stride 行跨度, w 有效列数, h 行数, originY 纵轴起点, inverse 是否逆变换
func liftCols53RowMajorI64(data []int64, stride, w, h, originY int, inverse bool) {
	if w == 0 || h == 0 {
		return
	}
	if h == 1 {
		if originY&1 != 0 {
			row := data[:w]
			if inverse {
				for x := range row {
					row[x] >>= 1
				}
			} else {
				for x := range row {
					row[x] <<= 1
				}
			}
		}
		return
	}
	last := h - 1
	predInv := func(dst, a, b []int64) {
		_ = a[w-1]
		_ = b[w-1]
		for x := range w {
			dst[x] -= (a[x] + b[x] + 2) >> 2
		}
	}
	updInv := func(dst, a, b []int64) {
		_ = a[w-1]
		_ = b[w-1]
		for x := range w {
			dst[x] += (a[x] + b[x]) >> 1
		}
	}
	predFwd := func(dst, a, b []int64) {
		_ = a[w-1]
		_ = b[w-1]
		for x := range w {
			dst[x] -= (a[x] + b[x]) >> 1
		}
	}
	updFwd := func(dst, a, b []int64) {
		_ = a[w-1]
		_ = b[w-1]
		for x := range w {
			dst[x] += (a[x] + b[x] + 2) >> 2
		}
	}
	firstZero := originY&1 == 0
	step1, step2 := predInv, updInv
	if !inverse {
		firstZero = !firstZero
		step1, step2 = predFwd, updFwd
	}
	if firstZero {
		step1(data[:w], data[stride:stride+w], data[stride:stride+w])
		for y := 2; y < last; y += 2 {
			rPrev := data[(y-2)*stride : (y-2)*stride+w]
			rOdd := data[(y-1)*stride : (y-1)*stride+w]
			rCur := data[y*stride : y*stride+w]
			rNext := data[(y+1)*stride : (y+1)*stride+w]
			step1(rCur, rOdd, rNext)
			step2(rOdd, rPrev, rCur)
		}
		if last&1 == 0 {
			rPrev := data[(last-2)*stride : (last-2)*stride+w]
			rOdd := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			step1(rLast, rOdd, rOdd)
			step2(rOdd, rPrev, rLast)
		} else {
			rPrev := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			step2(rLast, rPrev, rPrev)
		}
		return
	}
	if last == 1 {
		r0 := data[:w]
		r1 := data[stride : stride+w]
		step1(r1, r0, r0)
		step2(r0, r1, r1)
		return
	}
	r0 := data[:w]
	r1 := data[stride : stride+w]
	r2 := data[2*stride : 2*stride+w]
	step1(r1, r0, r2)
	step2(r0, r1, r1)
	for y := 3; y < last; y += 2 {
		rPrev := data[(y-2)*stride : (y-2)*stride+w]
		rEven := data[(y-1)*stride : (y-1)*stride+w]
		rCur := data[y*stride : y*stride+w]
		rNext := data[(y+1)*stride : (y+1)*stride+w]
		step1(rCur, rEven, rNext)
		step2(rEven, rPrev, rCur)
	}
	if last&1 == 1 {
		rPrev := data[(last-2)*stride : (last-2)*stride+w]
		rEven := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		step1(rLast, rEven, rEven)
		step2(rEven, rPrev, rLast)
	} else {
		rPrev := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		step2(rLast, rPrev, rPrev)
	}
}

// liftCols97PairF32 行主序原地单趟融合执行两轮float32垂直9/7提升，通过SIMD按行向量化
// 入参: data 交错行主序样本, stride 行跨度, w 有效列数, h 行数, parityFirst 首轮奇偶性, f1 首轮系数, f2 次轮系数
func liftCols97PairF32(data []float32, stride, w, h, parityFirst int, f1, f2 float32) {
	last := h - 1
	if parityFirst == 0 {
		simdLift97RowF32(data[:w], data[stride:stride+w], data[stride:stride+w], f1)
		for y := 2; y < last; y += 2 {
			rPrev := data[(y-2)*stride : (y-2)*stride+w]
			rOdd := data[(y-1)*stride : (y-1)*stride+w]
			rCur := data[y*stride : y*stride+w]
			rNext := data[(y+1)*stride : (y+1)*stride+w]
			simdLift97RowF32(rCur, rOdd, rNext, f1)
			simdLift97RowF32(rOdd, rPrev, rCur, f2)
		}
		if last&1 == 0 {
			rPrev := data[(last-2)*stride : (last-2)*stride+w]
			rOdd := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			simdLift97RowF32(rLast, rOdd, rOdd, f1)
			simdLift97RowF32(rOdd, rPrev, rLast, f2)
		} else {
			rPrev := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			simdLift97RowF32(rLast, rPrev, rPrev, f2)
		}
		return
	}
	if last == 1 {
		r0 := data[:w]
		r1 := data[stride : stride+w]
		simdLift97RowF32(r1, r0, r0, f1)
		simdLift97RowF32(r0, r1, r1, f2)
		return
	}
	r0 := data[:w]
	r1 := data[stride : stride+w]
	r2 := data[2*stride : 2*stride+w]
	simdLift97RowF32(r1, r0, r2, f1)
	simdLift97RowF32(r0, r1, r1, f2)
	for y := 3; y < last; y += 2 {
		rPrev := data[(y-2)*stride : (y-2)*stride+w]
		rEven := data[(y-1)*stride : (y-1)*stride+w]
		rCur := data[y*stride : y*stride+w]
		rNext := data[(y+1)*stride : (y+1)*stride+w]
		simdLift97RowF32(rCur, rEven, rNext, f1)
		simdLift97RowF32(rEven, rPrev, rCur, f2)
	}
	if last&1 == 1 {
		rPrev := data[(last-2)*stride : (last-2)*stride+w]
		rEven := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		simdLift97RowF32(rLast, rEven, rEven, f1)
		simdLift97RowF32(rEven, rPrev, rLast, f2)
	} else {
		rPrev := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		simdLift97RowF32(rLast, rPrev, rPrev, f2)
	}
}

// liftCols97PairOutF32 行主序单趟融合执行两轮float32垂直9/7提升并单向写入目标缓冲，借L1双行缓冲消除目标回读冲突
// 入参: dst 输出行主序样本, dstStride 输出行跨度, src 输入行主序样本, srcStride 输入行跨度, w 有效列数, h 行数, parityFirst 首轮奇偶性, f1 首轮系数, f2 次轮系数
func liftCols97PairOutF32(dst []float32, dstStride int, src []float32, srcStride, w, h, parityFirst int, f1, f2 float32) {
	var bufA, bufB [waveletColStrip]float32
	prevBuf := bufA[:w]
	curBuf := bufB[:w]
	last := h - 1
	if parityFirst == 0 {
		simdLift97OutRowF32(prevBuf, src[:w], src[srcStride:srcStride+w], src[srcStride:srcStride+w], f1)
		copy(dst[:w], prevBuf)
		for y := 2; y < last; y += 2 {
			dOdd := dst[(y-1)*dstStride : (y-1)*dstStride+w]
			sOdd := src[(y-1)*srcStride : (y-1)*srcStride+w]
			sCur := src[y*srcStride : y*srcStride+w]
			sNext := src[(y+1)*srcStride : (y+1)*srcStride+w]
			simdLift97OutRowF32(curBuf, sCur, sOdd, sNext, f1)
			simdLift97OutRowF32(dOdd, sOdd, prevBuf, curBuf, f2)
			copy(dst[y*dstStride:y*dstStride+w], curBuf)
			prevBuf, curBuf = curBuf, prevBuf
		}
		if last&1 == 0 {
			dOdd := dst[(last-1)*dstStride : (last-1)*dstStride+w]
			sOdd := src[(last-1)*srcStride : (last-1)*srcStride+w]
			sLast := src[last*srcStride : last*srcStride+w]
			simdLift97OutRowF32(curBuf, sLast, sOdd, sOdd, f1)
			simdLift97OutRowF32(dOdd, sOdd, prevBuf, curBuf, f2)
			copy(dst[last*dstStride:last*dstStride+w], curBuf)
		} else {
			dLast := dst[last*dstStride : last*dstStride+w]
			sLast := src[last*srcStride : last*srcStride+w]
			simdLift97OutRowF32(dLast, sLast, prevBuf, prevBuf, f2)
		}
		return
	}
	if last == 1 {
		s0 := src[:w]
		s1 := src[srcStride : srcStride+w]
		simdLift97OutRowF32(prevBuf, s1, s0, s0, f1)
		simdLift97OutRowF32(dst[:w], s0, prevBuf, prevBuf, f2)
		copy(dst[dstStride:dstStride+w], prevBuf)
		return
	}
	s0 := src[:w]
	s1 := src[srcStride : srcStride+w]
	s2 := src[2*srcStride : 2*srcStride+w]
	simdLift97OutRowF32(prevBuf, s1, s0, s2, f1)
	simdLift97OutRowF32(dst[:w], s0, prevBuf, prevBuf, f2)
	copy(dst[dstStride:dstStride+w], prevBuf)
	for y := 3; y < last; y += 2 {
		dEven := dst[(y-1)*dstStride : (y-1)*dstStride+w]
		sEven := src[(y-1)*srcStride : (y-1)*srcStride+w]
		sCur := src[y*srcStride : y*srcStride+w]
		sNext := src[(y+1)*srcStride : (y+1)*srcStride+w]
		simdLift97OutRowF32(curBuf, sCur, sEven, sNext, f1)
		simdLift97OutRowF32(dEven, sEven, prevBuf, curBuf, f2)
		copy(dst[y*dstStride:y*dstStride+w], curBuf)
		prevBuf, curBuf = curBuf, prevBuf
	}
	if last&1 == 1 {
		dEven := dst[(last-1)*dstStride : (last-1)*dstStride+w]
		sEven := src[(last-1)*srcStride : (last-1)*srcStride+w]
		sLast := src[last*srcStride : last*srcStride+w]
		simdLift97OutRowF32(curBuf, sLast, sEven, sEven, f1)
		simdLift97OutRowF32(dEven, sEven, prevBuf, curBuf, f2)
		copy(dst[last*dstStride:last*dstStride+w], curBuf)
	} else {
		dLast := dst[last*dstStride : last*dstStride+w]
		sLast := src[last*srcStride : last*srcStride+w]
		simdLift97OutRowF32(dLast, sLast, prevBuf, prevBuf, f2)
	}
}

// liftCols97PairF64 行主序原地单趟融合执行两轮float64垂直9/7提升，通过SIMD按行向量化
// 入参: data 交错行主序样本, stride 行跨度, w 有效列数, h 行数, parityFirst 首轮奇偶性, f1 首轮系数, f2 次轮系数
func liftCols97PairF64(data []float64, stride, w, h, parityFirst int, f1, f2 float64) {
	last := h - 1
	if parityFirst == 0 {
		simdLift97RowF64(data[:w], data[stride:stride+w], data[stride:stride+w], f1)
		for y := 2; y < last; y += 2 {
			rPrev := data[(y-2)*stride : (y-2)*stride+w]
			rOdd := data[(y-1)*stride : (y-1)*stride+w]
			rCur := data[y*stride : y*stride+w]
			rNext := data[(y+1)*stride : (y+1)*stride+w]
			simdLift97RowF64(rCur, rOdd, rNext, f1)
			simdLift97RowF64(rOdd, rPrev, rCur, f2)
		}
		if last&1 == 0 {
			rPrev := data[(last-2)*stride : (last-2)*stride+w]
			rOdd := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			simdLift97RowF64(rLast, rOdd, rOdd, f1)
			simdLift97RowF64(rOdd, rPrev, rLast, f2)
		} else {
			rPrev := data[(last-1)*stride : (last-1)*stride+w]
			rLast := data[last*stride : last*stride+w]
			simdLift97RowF64(rLast, rPrev, rPrev, f2)
		}
		return
	}
	if last == 1 {
		r0 := data[:w]
		r1 := data[stride : stride+w]
		simdLift97RowF64(r1, r0, r0, f1)
		simdLift97RowF64(r0, r1, r1, f2)
		return
	}
	r0 := data[:w]
	r1 := data[stride : stride+w]
	r2 := data[2*stride : 2*stride+w]
	simdLift97RowF64(r1, r0, r2, f1)
	simdLift97RowF64(r0, r1, r1, f2)
	for y := 3; y < last; y += 2 {
		rPrev := data[(y-2)*stride : (y-2)*stride+w]
		rEven := data[(y-1)*stride : (y-1)*stride+w]
		rCur := data[y*stride : y*stride+w]
		rNext := data[(y+1)*stride : (y+1)*stride+w]
		simdLift97RowF64(rCur, rEven, rNext, f1)
		simdLift97RowF64(rEven, rPrev, rCur, f2)
	}
	if last&1 == 1 {
		rPrev := data[(last-2)*stride : (last-2)*stride+w]
		rEven := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		simdLift97RowF64(rLast, rEven, rEven, f1)
		simdLift97RowF64(rEven, rPrev, rLast, f2)
	} else {
		rPrev := data[(last-1)*stride : (last-1)*stride+w]
		rLast := data[last*stride : last*stride+w]
		simdLift97RowF64(rLast, rPrev, rPrev, f2)
	}
}

// liftCols97PairOutF64 行主序单趟融合执行两轮float64垂直9/7提升并单向写入目标缓冲，借L1双行缓冲消除目标回读冲突
// 入参: dst 输出行主序样本, dstStride 输出行跨度, src 输入行主序样本, srcStride 输入行跨度, w 有效列数, h 行数, parityFirst 首轮奇偶性, f1 首轮系数, f2 次轮系数
func liftCols97PairOutF64(dst []float64, dstStride int, src []float64, srcStride, w, h, parityFirst int, f1, f2 float64) {
	var bufA, bufB [waveletColStrip]float64
	prevBuf := bufA[:w]
	curBuf := bufB[:w]
	last := h - 1
	if parityFirst == 0 {
		simdLift97OutRowF64(prevBuf, src[:w], src[srcStride:srcStride+w], src[srcStride:srcStride+w], f1)
		copy(dst[:w], prevBuf)
		for y := 2; y < last; y += 2 {
			dOdd := dst[(y-1)*dstStride : (y-1)*dstStride+w]
			sOdd := src[(y-1)*srcStride : (y-1)*srcStride+w]
			sCur := src[y*srcStride : y*srcStride+w]
			sNext := src[(y+1)*srcStride : (y+1)*srcStride+w]
			simdLift97OutRowF64(curBuf, sCur, sOdd, sNext, f1)
			simdLift97OutRowF64(dOdd, sOdd, prevBuf, curBuf, f2)
			copy(dst[y*dstStride:y*dstStride+w], curBuf)
			prevBuf, curBuf = curBuf, prevBuf
		}
		if last&1 == 0 {
			dOdd := dst[(last-1)*dstStride : (last-1)*dstStride+w]
			sOdd := src[(last-1)*srcStride : (last-1)*srcStride+w]
			sLast := src[last*srcStride : last*srcStride+w]
			simdLift97OutRowF64(curBuf, sLast, sOdd, sOdd, f1)
			simdLift97OutRowF64(dOdd, sOdd, prevBuf, curBuf, f2)
			copy(dst[last*dstStride:last*dstStride+w], curBuf)
		} else {
			dLast := dst[last*dstStride : last*dstStride+w]
			sLast := src[last*srcStride : last*srcStride+w]
			simdLift97OutRowF64(dLast, sLast, prevBuf, prevBuf, f2)
		}
		return
	}
	if last == 1 {
		s0 := src[:w]
		s1 := src[srcStride : srcStride+w]
		simdLift97OutRowF64(prevBuf, s1, s0, s0, f1)
		simdLift97OutRowF64(dst[:w], s0, prevBuf, prevBuf, f2)
		copy(dst[dstStride:dstStride+w], prevBuf)
		return
	}
	s0 := src[:w]
	s1 := src[srcStride : srcStride+w]
	s2 := src[2*srcStride : 2*srcStride+w]
	simdLift97OutRowF64(prevBuf, s1, s0, s2, f1)
	simdLift97OutRowF64(dst[:w], s0, prevBuf, prevBuf, f2)
	copy(dst[dstStride:dstStride+w], prevBuf)
	for y := 3; y < last; y += 2 {
		dEven := dst[(y-1)*dstStride : (y-1)*dstStride+w]
		sEven := src[(y-1)*srcStride : (y-1)*srcStride+w]
		sCur := src[y*srcStride : y*srcStride+w]
		sNext := src[(y+1)*srcStride : (y+1)*srcStride+w]
		simdLift97OutRowF64(curBuf, sCur, sEven, sNext, f1)
		simdLift97OutRowF64(dEven, sEven, prevBuf, curBuf, f2)
		copy(dst[y*dstStride:y*dstStride+w], curBuf)
		prevBuf, curBuf = curBuf, prevBuf
	}
	if last&1 == 1 {
		dEven := dst[(last-1)*dstStride : (last-1)*dstStride+w]
		sEven := src[(last-1)*srcStride : (last-1)*srcStride+w]
		sLast := src[last*srcStride : last*srcStride+w]
		simdLift97OutRowF64(curBuf, sLast, sEven, sEven, f1)
		simdLift97OutRowF64(dEven, sEven, prevBuf, curBuf, f2)
		copy(dst[last*dstStride:last*dstStride+w], curBuf)
	} else {
		dLast := dst[last*dstStride : last*dstStride+w]
		sLast := src[last*srcStride : last*srcStride+w]
		simdLift97OutRowF64(dLast, sLast, prevBuf, prevBuf, f2)
	}
}

// waveletRow53InverseI32 通过分离高低频SIMD原地执行分区int32行5/3逆小波变换
// 入参: row 分区行切片, scratch 长度不小于lowCount的临时缓冲, originX 横轴起点
func waveletRow53InverseI32(row, scratch []int32, originX int) {
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	loSrc := row[:lowCount]
	hiSrc := row[lowCount:]
	sLo := scratch[:lowCount]
	if even == 0 {
		sLo[0] = loSrc[0] - ((hiSrc[0] + hiSrc[0] + 2) >> 2)
		if highCount > 1 {
			simdLift53InvPredictOutRowI32(sLo[1:highCount], loSrc[1:highCount], hiSrc[:highCount-1], hiSrc[1:highCount])
		}
		if lowCount > highCount {
			sLo[lowCount-1] = loSrc[lowCount-1] - ((hiSrc[highCount-1] + hiSrc[highCount-1] + 2) >> 2)
		}
		pairs := lowCount - 1
		if pairs > 0 {
			simdLift53InvUpdateInterleaveI32(row[:pairs*2], hiSrc[:pairs], sLo[:pairs], sLo[1:pairs+1], false)
		}
		if lowCount == highCount {
			lastLo := sLo[lowCount-1]
			row[n-2] = lastLo
			row[n-1] = hiSrc[highCount-1] + ((lastLo + lastLo) >> 1)
		} else {
			row[n-1] = sLo[lowCount-1]
		}
		return
	}
	mid := highCount - 1
	if mid > 0 {
		simdLift53InvPredictOutRowI32(sLo[:mid], loSrc[:mid], hiSrc[:mid], hiSrc[1:mid+1])
	}
	if highCount == lowCount {
		sLo[lowCount-1] = loSrc[lowCount-1] - ((hiSrc[highCount-1] + hiSrc[highCount-1] + 2) >> 2)
	}
	lo0 := sLo[0]
	h0 := hiSrc[0] + ((lo0 + lo0) >> 1)
	row[0] = h0
	row[1] = lo0
	if lowCount > 1 {
		simdLift53InvUpdateInterleaveI32(row[2:lowCount*2], hiSrc[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], true)
	}
	if highCount > lowCount {
		lastLo := sLo[lowCount-1]
		row[n-1] = hiSrc[highCount-1] + ((lastLo + lastLo) >> 1)
	}
}

// waveletRow53InverseInterleavedI32 通过解交错与分离高频SIMD执行交错int32行5/3逆小波变换
// 入参: row 交错行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow53InverseInterleavedI32(row, scratch []int32, originX int) {
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	if even == 0 {
		simdDeinterleaveI32(sLo[:highCount], sHi[:highCount], row[:highCount*2])
		if lowCount > highCount {
			sLo[lowCount-1] = row[n-1]
		}
		sLo[0] -= (sHi[0] + sHi[0] + 2) >> 2
		if highCount > 1 {
			simdLift53InvPredictRowI32(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount])
		}
		if lowCount > highCount {
			sLo[lowCount-1] -= (sHi[highCount-1] + sHi[highCount-1] + 2) >> 2
		}
		pairs := lowCount - 1
		if pairs > 0 {
			simdLift53InvUpdateInterleaveI32(row[:pairs*2], sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], false)
		}
		if lowCount == highCount {
			lastLo := sLo[lowCount-1]
			row[n-2] = lastLo
			row[n-1] = sHi[highCount-1] + ((lastLo + lastLo) >> 1)
		} else {
			row[n-1] = sLo[lowCount-1]
		}
		return
	}
	simdDeinterleaveI32(sHi[:lowCount], sLo[:lowCount], row[:lowCount*2])
	if highCount > lowCount {
		sHi[highCount-1] = row[n-1]
	}
	mid := highCount - 1
	if mid > 0 {
		simdLift53InvPredictRowI32(sLo[:mid], sHi[:mid], sHi[1:mid+1])
	}
	if highCount == lowCount {
		sLo[lowCount-1] -= (sHi[highCount-1] + sHi[highCount-1] + 2) >> 2
	}
	lo0 := sLo[0]
	row[0] = sHi[0] + ((lo0 + lo0) >> 1)
	row[1] = lo0
	if lowCount > 1 {
		simdLift53InvUpdateInterleaveI32(row[2:lowCount*2], sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], true)
	}
	if highCount > lowCount {
		lastLo := sLo[lowCount-1]
		row[n-1] = sHi[highCount-1] + ((lastLo + lastLo) >> 1)
	}
}

// waveletRow53ForwardI32 通过解交错与分离高低频SIMD原地执行int32行5/3正小波变换并分区写回
// 入参: row 交错源行切片（原地分区输出）, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow53ForwardI32(row, scratch []int32, originX int) {
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	dstLo := row[:lowCount]
	dstHi := row[lowCount:n]
	if even == 0 {
		simdDeinterleaveI32(sLo[:highCount], sHi[:highCount], row[:highCount*2])
		if lowCount > highCount {
			sLo[lowCount-1] = row[n-1]
		}
		pairs := lowCount - 1
		if pairs > 0 {
			simdLift53FwdPredictOutRowI32(dstHi[:pairs], sHi[:pairs], sLo[:pairs], sLo[1:pairs+1])
		}
		if lowCount == highCount {
			lastLo := sLo[lowCount-1]
			dstHi[highCount-1] = sHi[highCount-1] - ((lastLo + lastLo) >> 1)
		}
		dstLo[0] = sLo[0] + ((dstHi[0] + dstHi[0] + 2) >> 2)
		if highCount > 1 {
			simdLift53FwdUpdateOutRowI32(dstLo[1:highCount], sLo[1:highCount], dstHi[:highCount-1], dstHi[1:highCount])
		}
		if lowCount > highCount {
			lastHi := dstHi[highCount-1]
			dstLo[lowCount-1] = sLo[lowCount-1] + ((lastHi + lastHi + 2) >> 2)
		}
		return
	}
	simdDeinterleaveI32(sHi[:lowCount], sLo[:lowCount], row[:lowCount*2])
	if highCount > lowCount {
		sHi[highCount-1] = row[n-1]
	}
	dstHi[0] = sHi[0] - ((sLo[0] + sLo[0]) >> 1)
	if lowCount > 1 {
		simdLift53FwdPredictOutRowI32(dstHi[1:lowCount], sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount])
	}
	if highCount > lowCount {
		lastLo := sLo[lowCount-1]
		dstHi[highCount-1] = sHi[highCount-1] - ((lastLo + lastLo) >> 1)
	}
	mid := highCount - 1
	if mid > 0 {
		simdLift53FwdUpdateOutRowI32(dstLo[:mid], sLo[:mid], dstHi[:mid], dstHi[1:mid+1])
	}
	if highCount == lowCount {
		lastHi := dstHi[highCount-1]
		dstLo[lowCount-1] = sLo[lowCount-1] + ((lastHi + lastHi + 2) >> 2)
	}
}

// liftSplit97InverseF32 对已缩放分离的低频和高频float32切片执行4轮SIMD提升并交错写回目标行
// 入参: row 交错目标行, sLo 已缩放低频, sHi 已缩放高频, even 起点奇偶性
func liftSplit97InverseF32(row, sLo, sHi []float32, even int) {
	n := len(row)
	lowCount := len(sLo)
	highCount := len(sHi)
	if even == 0 {
		pairs := lowCount - 1
		sLo[0] = sLo[0] + float32((-liftDelta32)*(sHi[0]+sHi[0]))
		if highCount > 1 {
			simdLift97RowF32(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount], -liftDelta32)
		}
		if lowCount > highCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float32((-liftDelta32)*(sHi[highCount-1]+sHi[highCount-1]))
		}
		if pairs > 0 {
			simdLift97RowF32(sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], -liftGamma32)
		}
		if lowCount == highCount {
			sHi[highCount-1] = sHi[highCount-1] + float32((-liftGamma32)*(sLo[lowCount-1]+sLo[lowCount-1]))
		}
		sLo[0] = sLo[0] + float32((-liftBeta32)*(sHi[0]+sHi[0]))
		if highCount > 1 {
			simdLift97RowF32(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount], -liftBeta32)
		}
		if lowCount > highCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float32((-liftBeta32)*(sHi[highCount-1]+sHi[highCount-1]))
		}
		if pairs > 0 {
			simdLift97InterleaveF32(row[:pairs*2], sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], -liftAlpha32, false)
		}
		if lowCount == highCount {
			lastLo := sLo[lowCount-1]
			row[n-2] = lastLo
			row[n-1] = sHi[highCount-1] + float32((-liftAlpha32)*(lastLo+lastLo))
		} else {
			row[n-1] = sLo[lowCount-1]
		}
		return
	}
	mid := highCount - 1
	if mid > 0 {
		simdLift97RowF32(sLo[:mid], sHi[:mid], sHi[1:mid+1], -liftDelta32)
	}
	if highCount == lowCount {
		sLo[lowCount-1] = sLo[lowCount-1] + float32((-liftDelta32)*(sHi[highCount-1]+sHi[highCount-1]))
	}
	sHi[0] = sHi[0] + float32((-liftGamma32)*(sLo[0]+sLo[0]))
	if lowCount > 1 {
		simdLift97RowF32(sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], -liftGamma32)
	}
	if highCount > lowCount {
		sHi[highCount-1] = sHi[highCount-1] + float32((-liftGamma32)*(sLo[lowCount-1]+sLo[lowCount-1]))
	}
	if mid > 0 {
		simdLift97RowF32(sLo[:mid], sHi[:mid], sHi[1:mid+1], -liftBeta32)
	}
	if highCount == lowCount {
		sLo[lowCount-1] = sLo[lowCount-1] + float32((-liftBeta32)*(sHi[highCount-1]+sHi[highCount-1]))
	}
	lo0 := sLo[0]
	row[0] = sHi[0] + float32((-liftAlpha32)*(lo0+lo0))
	row[1] = lo0
	if lowCount > 1 {
		simdLift97InterleaveF32(row[2:lowCount*2], sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], -liftAlpha32, true)
	}
	if highCount > lowCount {
		lastLo := sLo[lowCount-1]
		row[n-1] = sHi[highCount-1] + float32((-liftAlpha32)*(lastLo+lastLo))
	}
}

// waveletRow97InverseF32 通过单趟融合SIMD原地执行分区float32行9/7逆小波变换
// 入参: row 分区行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow97InverseF32(row, scratch []float32, originX int) {
	if simdWaveletRow97InverseF32(row, scratch, originX) {
		return
	}
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	simdScaleCopyRowF32(sLo, row[:lowCount], liftScale32)
	simdScaleCopyRowF32(sHi, row[lowCount:], invLiftScale32)
	liftSplit97InverseF32(row, sLo, sHi, even)
}

// waveletRow97InverseInterleavedF32 通过解交错缩放与分离SIMD执行交错float32行9/7逆小波变换
// 入参: row 交错行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow97InverseInterleavedF32(row, scratch []float32, originX int) {
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	if even == 0 {
		simdDeinterleaveScaleF32(sLo[:highCount], sHi[:highCount], row[:highCount*2], liftScale32, invLiftScale32)
		if lowCount > highCount {
			sLo[lowCount-1] = row[n-1] * liftScale32
		}
	} else {
		simdDeinterleaveScaleF32(sHi[:lowCount], sLo[:lowCount], row[:lowCount*2], invLiftScale32, liftScale32)
		if highCount > lowCount {
			sHi[highCount-1] = row[n-1] * invLiftScale32
		}
	}
	liftSplit97InverseF32(row, sLo, sHi, even)
}

// waveletRow97ForwardF32 通过单趟融合SIMD原地执行float32行9/7正小波变换并缩放分区写回
// 入参: row 交错源行切片（原地分区输出）, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow97ForwardF32(row, scratch []float32, originX int) {
	if simdWaveletRow97ForwardF32(row, scratch, originX) {
		return
	}
	if len(row) < 2 {
		wavelet97ForwardF32(row, originX)
		return
	}
	odd := 1 - (originX & 1)
	lift97PairIntoF32(scratch, row, odd, liftAlpha32, liftBeta32)
	lift97PairIntoF32(scratch, scratch, odd, liftGamma32, liftDelta32)
	waveletRepackScale97F32(row, scratch, originX)
}

// liftSplit97InverseF64 对已缩放分离的低频和高频float64切片执行4轮SIMD提升并交错写回目标行
// 入参: row 交错目标行, sLo 已缩放低频, sHi 已缩放高频, even 起点奇偶性
func liftSplit97InverseF64(row, sLo, sHi []float64, even int) {
	n := len(row)
	lowCount := len(sLo)
	highCount := len(sHi)
	if even == 0 {
		pairs := lowCount - 1
		sLo[0] = sLo[0] + float64((-liftDelta)*(sHi[0]+sHi[0]))
		if highCount > 1 {
			simdLift97RowF64(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount], -liftDelta)
		}
		if lowCount > highCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float64((-liftDelta)*(sHi[highCount-1]+sHi[highCount-1]))
		}
		if pairs > 0 {
			simdLift97RowF64(sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], -liftGamma)
		}
		if lowCount == highCount {
			sHi[highCount-1] = sHi[highCount-1] + float64((-liftGamma)*(sLo[lowCount-1]+sLo[lowCount-1]))
		}
		sLo[0] = sLo[0] + float64((-liftBeta)*(sHi[0]+sHi[0]))
		if highCount > 1 {
			simdLift97RowF64(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount], -liftBeta)
		}
		if lowCount > highCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float64((-liftBeta)*(sHi[highCount-1]+sHi[highCount-1]))
		}
		if pairs > 0 {
			simdLift97InterleaveF64(row[:pairs*2], sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], -liftAlpha, false)
		}
		if lowCount == highCount {
			lastLo := sLo[lowCount-1]
			row[n-2] = lastLo
			row[n-1] = sHi[highCount-1] + float64((-liftAlpha)*(lastLo+lastLo))
		} else {
			row[n-1] = sLo[lowCount-1]
		}
		return
	}
	mid := highCount - 1
	if mid > 0 {
		simdLift97RowF64(sLo[:mid], sHi[:mid], sHi[1:mid+1], -liftDelta)
	}
	if highCount == lowCount {
		sLo[lowCount-1] = sLo[lowCount-1] + float64((-liftDelta)*(sHi[highCount-1]+sHi[highCount-1]))
	}
	sHi[0] = sHi[0] + float64((-liftGamma)*(sLo[0]+sLo[0]))
	if lowCount > 1 {
		simdLift97RowF64(sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], -liftGamma)
	}
	if highCount > lowCount {
		sHi[highCount-1] = sHi[highCount-1] + float64((-liftGamma)*(sLo[lowCount-1]+sLo[lowCount-1]))
	}
	if mid > 0 {
		simdLift97RowF64(sLo[:mid], sHi[:mid], sHi[1:mid+1], -liftBeta)
	}
	if highCount == lowCount {
		sLo[lowCount-1] = sLo[lowCount-1] + float64((-liftBeta)*(sHi[highCount-1]+sHi[highCount-1]))
	}
	lo0 := sLo[0]
	row[0] = sHi[0] + float64((-liftAlpha)*(lo0+lo0))
	row[1] = lo0
	if lowCount > 1 {
		simdLift97InterleaveF64(row[2:lowCount*2], sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], -liftAlpha, true)
	}
	if highCount > lowCount {
		lastLo := sLo[lowCount-1]
		row[n-1] = sHi[highCount-1] + float64((-liftAlpha)*(lastLo+lastLo))
	}
}

// waveletRow97InverseF64 通过单趟融合SIMD原地执行分区float64行9/7逆小波变换
// 入参: row 分区行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow97InverseF64(row, scratch []float64, originX int) {
	if simdWaveletRow97InverseF64(row, scratch, originX) {
		return
	}
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	simdScaleCopyRowF64(sLo, row[:lowCount], liftScale)
	simdScaleCopyRowF64(sHi, row[lowCount:], invLiftScale)
	liftSplit97InverseF64(row, sLo, sHi, even)
}

// waveletRow97InverseInterleavedF64 通过解交错缩放与分离SIMD执行交错float64行9/7逆小波变换
// 入参: row 交错行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow97InverseInterleavedF64(row, scratch []float64, originX int) {
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	if even == 0 {
		simdDeinterleaveScaleF64(sLo[:highCount], sHi[:highCount], row[:highCount*2], liftScale, invLiftScale)
		if lowCount > highCount {
			sLo[lowCount-1] = row[n-1] * liftScale
		}
	} else {
		simdDeinterleaveScaleF64(sHi[:lowCount], sLo[:lowCount], row[:lowCount*2], invLiftScale, liftScale)
		if highCount > lowCount {
			sHi[highCount-1] = row[n-1] * invLiftScale
		}
	}
	liftSplit97InverseF64(row, sLo, sHi, even)
}

// waveletRow97ForwardF64 通过单趟融合SIMD原地执行float64行9/7正小波变换并缩放分区写回
// 入参: row 交错源行切片（原地分区输出）, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
func waveletRow97ForwardF64(row, scratch []float64, originX int) {
	if simdWaveletRow97ForwardF64(row, scratch, originX) {
		return
	}
	n := len(row)
	even := originX & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	sLo := scratch[:lowCount]
	sHi := scratch[lowCount:n]
	if even == 0 {
		simdDeinterleaveF64(sLo[:highCount], sHi[:highCount], row[:highCount*2])
		if lowCount > highCount {
			sLo[lowCount-1] = row[n-1]
		}
		pairs := lowCount - 1
		if pairs > 0 {
			simdLift97RowF64(sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], liftAlpha)
		}
		if lowCount == highCount {
			sHi[highCount-1] = sHi[highCount-1] + float64(liftAlpha*(sLo[lowCount-1]+sLo[lowCount-1]))
		}
		sLo[0] = sLo[0] + float64(liftBeta*(sHi[0]+sHi[0]))
		if highCount > 1 {
			simdLift97RowF64(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount], liftBeta)
		}
		if lowCount > highCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float64(liftBeta*(sHi[highCount-1]+sHi[highCount-1]))
		}
		if pairs > 0 {
			simdLift97RowF64(sHi[:pairs], sLo[:pairs], sLo[1:pairs+1], liftGamma)
		}
		if lowCount == highCount {
			sHi[highCount-1] = sHi[highCount-1] + float64(liftGamma*(sLo[lowCount-1]+sLo[lowCount-1]))
		}
		sLo[0] = sLo[0] + float64(liftDelta*(sHi[0]+sHi[0]))
		if highCount > 1 {
			simdLift97RowF64(sLo[1:highCount], sHi[:highCount-1], sHi[1:highCount], liftDelta)
		}
		if lowCount > highCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float64(liftDelta*(sHi[highCount-1]+sHi[highCount-1]))
		}
	} else {
		simdDeinterleaveF64(sHi[:lowCount], sLo[:lowCount], row[:lowCount*2])
		if highCount > lowCount {
			sHi[highCount-1] = row[n-1]
		}
		mid := highCount - 1
		sHi[0] = sHi[0] + float64(liftAlpha*(sLo[0]+sLo[0]))
		if lowCount > 1 {
			simdLift97RowF64(sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], liftAlpha)
		}
		if highCount > lowCount {
			sHi[highCount-1] = sHi[highCount-1] + float64(liftAlpha*(sLo[lowCount-1]+sLo[lowCount-1]))
		}
		if mid > 0 {
			simdLift97RowF64(sLo[:mid], sHi[:mid], sHi[1:mid+1], liftBeta)
		}
		if highCount == lowCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float64(liftBeta*(sHi[highCount-1]+sHi[highCount-1]))
		}
		sHi[0] = sHi[0] + float64(liftGamma*(sLo[0]+sLo[0]))
		if lowCount > 1 {
			simdLift97RowF64(sHi[1:lowCount], sLo[:lowCount-1], sLo[1:lowCount], liftGamma)
		}
		if highCount > lowCount {
			sHi[highCount-1] = sHi[highCount-1] + float64(liftGamma*(sLo[lowCount-1]+sLo[lowCount-1]))
		}
		if mid > 0 {
			simdLift97RowF64(sLo[:mid], sHi[:mid], sHi[1:mid+1], liftDelta)
		}
		if highCount == lowCount {
			sLo[lowCount-1] = sLo[lowCount-1] + float64(liftDelta*(sHi[highCount-1]+sHi[highCount-1]))
		}
	}
	simdScaleCopyRowF64(row[:lowCount], sLo, invLiftScale)
	simdScaleCopyRowF64(row[lowCount:], sHi, liftScale)
}

// waveletUnpack 将低频在前的分区排列解交错写入目标缓冲
// 入参: dst 交错输出缓冲, src 分区输入样本, origin 轴起点
func waveletUnpack[T waveletSample](dst, src []T, origin int) {
	n := len(src)
	if n == 0 {
		return
	}
	even := origin & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	lo, hi := src[:lowCount], src[lowCount:]
	_ = dst[n-1]
	if even == 0 {
		if highCount > 0 {
			_ = lo[highCount-1]
			_ = hi[highCount-1]
			for j := range highCount {
				dst[2*j] = lo[j]
				dst[2*j+1] = hi[j]
			}
		}
		if lowCount > highCount {
			dst[n-1] = lo[highCount]
		}
		return
	}
	if lowCount > 0 {
		_ = lo[lowCount-1]
		_ = hi[lowCount-1]
		for j := range lowCount {
			dst[2*j] = hi[j]
			dst[2*j+1] = lo[j]
		}
	}
	if highCount > lowCount {
		dst[n-1] = hi[lowCount]
	}
}

// waveletUnpackScale97 单遍完成9/7逆变换的解交错与归一化缩放
// 入参: dst 缩放后的交错输出缓冲, src 分区输入样本, origin 轴起点
func waveletUnpackScale97(dst, src []float64, origin int) {
	n := len(src)
	if n == 0 {
		return
	}
	even := origin & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	lo, hi := src[:lowCount], src[lowCount:]
	_ = dst[n-1]
	if even == 0 {
		if highCount > 0 {
			_ = lo[highCount-1]
			_ = hi[highCount-1]
			for j := range highCount {
				dst[2*j] = lo[j] * liftScale
				dst[2*j+1] = hi[j] * invLiftScale
			}
		}
		if lowCount > highCount {
			dst[n-1] = lo[highCount] * liftScale
		}
		return
	}
	if lowCount > 0 {
		_ = lo[lowCount-1]
		_ = hi[lowCount-1]
		for j := range lowCount {
			dst[2*j] = hi[j] * invLiftScale
			dst[2*j+1] = lo[j] * liftScale
		}
	}
	if highCount > lowCount {
		dst[n-1] = hi[lowCount] * invLiftScale
	}
}

// waveletRepack 将交错排列按低频在前写入目标缓冲
// 入参: dst 分区输出缓冲, src 交错输入样本, origin 轴起点
func waveletRepack[T waveletSample](dst, src []T, origin int) {
	n := len(src)
	if n == 0 {
		return
	}
	even := origin & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	lo, hi := dst[:lowCount], dst[lowCount:]
	_ = src[n-1]
	if even == 0 {
		if highCount > 0 {
			_ = lo[highCount-1]
			_ = hi[highCount-1]
			for j := range highCount {
				lo[j] = src[2*j]
				hi[j] = src[2*j+1]
			}
		}
		if lowCount > highCount {
			lo[highCount] = src[n-1]
		}
		return
	}
	if lowCount > 0 {
		_ = lo[lowCount-1]
		_ = hi[lowCount-1]
		for j := range lowCount {
			hi[j] = src[2*j]
			lo[j] = src[2*j+1]
		}
	}
	if highCount > lowCount {
		hi[lowCount] = src[n-1]
	}
}

// waveletRepackScale97 单遍完成9/7正变换的归一化缩放与分区重排
// 入参: dst 分区输出缓冲, src 交错输入样本, origin 轴起点
func waveletRepackScale97(dst, src []float64, origin int) {
	n := len(src)
	if n == 0 {
		return
	}
	even := origin & 1
	lowCount := (n + 1 - even) / 2
	highCount := n - lowCount
	lo, hi := dst[:lowCount], dst[lowCount:]
	_ = src[n-1]
	if even == 0 {
		if highCount > 0 {
			_ = lo[highCount-1]
			_ = hi[highCount-1]
			for j := range highCount {
				lo[j] = src[2*j] * invLiftScale
				hi[j] = src[2*j+1] * liftScale
			}
		}
		if lowCount > highCount {
			lo[highCount] = src[n-1] * invLiftScale
		}
		return
	}
	if lowCount > 0 {
		_ = lo[lowCount-1]
		_ = hi[lowCount-1]
		for j := range lowCount {
			hi[j] = src[2*j] * liftScale
			lo[j] = src[2*j+1] * invLiftScale
		}
	}
	if highCount > lowCount {
		hi[lowCount] = src[n-1] * liftScale
	}
}

// planWavelet 校验几何参数，计算工作并发数、行主序分块宽度和各分解级边界
// 入参: dataLen 样本切片长度, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: int 并发数, int 行主序分块列数, int 单Goroutine缓冲元素数, [33]image.Rectangle 各级边界, error 错误信息
func planWavelet(dataLen, stride int, bounds image.Rectangle, levels, workers int) (int, int, int, [33]image.Rectangle, error) {
	var stages [33]image.Rectangle
	w, h := bounds.Dx(), bounds.Dy()
	if levels < 0 || levels > 32 || w < 0 || h < 0 || stride < w || bounds.Min.X < 0 || bounds.Min.Y < 0 {
		return 0, 0, 0, stages, FormatError("wavelet geometry")
	}
	if w == 0 || h == 0 || levels == 0 {
		return 0, 0, 0, stages, nil
	}
	span, err := checkedMul(uint64(h-1), uint64(stride), uint64(dataLen))
	if err != nil || span+uint64(w) > uint64(dataLen) {
		return 0, 0, 0, stages, FormatError("wavelet buffer size")
	}
	nWorkers := 1
	if workers > 1 && uint64(w)*uint64(h) >= waveletParallelSamples {
		nWorkers = min(workers, max(1, w/64))
	}
	strip := min(waveletColStrip, w)
	perWorker := max(w, strip*h)
	stages[0] = bounds
	for i := 1; i <= levels; i++ {
		prev := stages[i-1]
		stages[i] = image.Rect(ceilDiv(prev.Min.X, 2), ceilDiv(prev.Min.Y, 2), ceilDiv(prev.Max.X, 2), ceilDiv(prev.Max.Y, 2))
	}
	return nWorkers, strip, perWorker, stages, nil
}

// transformWavelet53WithPool 使用可复用工作池与静态特化5/3提升路径执行二维多级变换
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformWavelet53WithPool[T int32 | int64](ctx context.Context, pool *waveletPool, data []T, stride int, bounds image.Rectangle, levels int, inverse bool, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireWaveletWork[T](nWorkers * perWorker)
	defer releaseWaveletWork(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for step := 0; step < levels; step++ {
		stage := step
		if inverse {
			stage = levels - 1 - step
		}
		b := stages[stage]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		if inverse {
			if err := waveletRows53(ctx, pool, data, stride, b, true, workBuf, perWorker, stageWorkers); err != nil {
				return err
			}
			if err := waveletCols53(ctx, pool, data, stride, b, true, workBuf, perWorker, strip, stageWorkers); err != nil {
				return err
			}
			continue
		}
		if err := waveletCols53(ctx, pool, data, stride, b, false, workBuf, perWorker, strip, stageWorkers); err != nil {
			return err
		}
		if err := waveletRows53(ctx, pool, data, stride, b, false, workBuf, perWorker, stageWorkers); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97WithPool 使用可复用工作池与融合9/7提升路径执行二维多级变换
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformWavelet97WithPool(ctx context.Context, pool *waveletPool, data []float64, stride int, bounds image.Rectangle, levels int, inverse bool, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat64Slice(nWorkers*perWorker, false)
	defer releaseFloat64Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for step := 0; step < levels; step++ {
		stage := step
		if inverse {
			stage = levels - 1 - step
		}
		b := stages[stage]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		if inverse {
			if err := waveletRows97(ctx, pool, data, stride, b, true, workBuf, perWorker, stageWorkers); err != nil {
				return err
			}
			if err := waveletCols97(ctx, pool, data, stride, b, true, workBuf, perWorker, strip, stageWorkers); err != nil {
				return err
			}
			continue
		}
		if err := waveletCols97(ctx, pool, data, stride, b, false, workBuf, perWorker, strip, stageWorkers); err != nil {
			return err
		}
		if err := waveletRows97(ctx, pool, data, stride, b, false, workBuf, perWorker, stageWorkers); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97F32WithPool 使用可复用工作池与行主序SIMD执行float32二维多级9/7逆变换
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97F32WithPool(ctx context.Context, pool *waveletPool, data []float32, stride int, bounds image.Rectangle, levels int, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat32Slice(nWorkers*perWorker, false)
	defer releaseFloat32Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for step := 0; step < levels; step++ {
		stage := levels - 1 - step
		b := stages[stage]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		if err := waveletRows97F32(ctx, pool, data, stride, b, workBuf, perWorker, stageWorkers); err != nil {
			return err
		}
		if err := waveletCols97F32(ctx, pool, data, stride, b, workBuf, perWorker, strip, stageWorkers); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97F32ForwardWithPool 使用可复用工作池与行主序SIMD执行float32二维多级9/7正变换
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97F32ForwardWithPool(ctx context.Context, pool *waveletPool, data []float32, stride int, bounds image.Rectangle, levels int, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat32Slice(nWorkers*perWorker, false)
	defer releaseFloat32Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for step := range levels {
		b := stages[step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		if err := waveletCols97F32Forward(ctx, pool, data, stride, b, workBuf, perWorker, strip, stageWorkers); err != nil {
			return err
		}
		if err := waveletRows97F32Forward(ctx, pool, data, stride, b, workBuf, perWorker, stageWorkers); err != nil {
			return err
		}
	}
	return nil
}

// planWaveletMulti 校验同构多分量几何参数，按总列条带数确定并发数与共享工作缓冲
// 入参: count 分量数, dataLen 单分量样本长度, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: int 并发数, int 行主序分块列数, int 单Goroutine缓冲元素数, [33]image.Rectangle 各级边界, error 错误信息
func planWaveletMulti(count, dataLen, stride int, bounds image.Rectangle, levels, workers int) (int, int, int, [33]image.Rectangle, error) {
	var stages [33]image.Rectangle
	w, h := bounds.Dx(), bounds.Dy()
	if count <= 0 || levels < 0 || levels > 32 || w < 0 || h < 0 || stride < w || bounds.Min.X < 0 || bounds.Min.Y < 0 {
		return 0, 0, 0, stages, FormatError("wavelet geometry")
	}
	if w == 0 || h == 0 || levels == 0 {
		return 0, 0, 0, stages, nil
	}
	span, err := checkedMul(uint64(h-1), uint64(stride), uint64(dataLen))
	if err != nil || span+uint64(w) > uint64(dataLen) {
		return 0, 0, 0, stages, FormatError("wavelet buffer size")
	}
	nWorkers := 1
	if workers > 1 && uint64(count)*uint64(w)*uint64(h) >= waveletParallelSamples {
		blocks := max(1, (w+waveletColStrip-1)/waveletColStrip)
		nWorkers = min(workers, max(count, count*blocks))
	}
	strip := min(waveletColStrip, w)
	perWorker := max(w, strip*h)
	stages[0] = bounds
	for i := 1; i <= levels; i++ {
		prev := stages[i-1]
		stages[i] = image.Rect(ceilDiv(prev.Min.X, 2), ceilDiv(prev.Min.Y, 2), ceilDiv(prev.Max.X, 2), ceilDiv(prev.Max.Y, 2))
	}
	return nWorkers, strip, perWorker, stages, nil
}

// transformWavelet53MultiWithPool 合并同构多分量二维多级5/3逆变换，低级跨分量零级间屏障并行、高级合并行列条带并行
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, planes 同构多分量样本切片组, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet53MultiWithPool[T int32 | int64](ctx context.Context, pool *waveletPool, planes [][]T, stride int, bounds image.Rectangle, levels int, workers int) error {
	count := len(planes)
	if count == 0 {
		return ctx.Err()
	}
	if count == 1 {
		return transformWavelet53WithPool(ctx, pool, planes[0], stride, bounds, levels, true, workers)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataLen := len(planes[0])
	for c := 1; c < count; c++ {
		if len(planes[c]) != dataLen {
			return FormatError("wavelet buffer size")
		}
	}
	nWorkers, strip, perWorker, stages, err := planWaveletMulti(count, dataLen, stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireWaveletWork[T](nWorkers * perWorker)
	defer releaseWaveletWork(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	_, isI32 := any(planes[0]).([]int32)
	splitStep := 0
	if nWorkers >= 2 {
		for splitStep < levels {
			b := stages[levels-1-splitStep]
			if uint64(b.Dx())*uint64(b.Dy()) >= waveletParallelSamples {
				break
			}
			splitStep++
		}
	}
	if splitStep > 0 {
		if err := pool.dispatchPure(ctx, min(nWorkers, count), count, func(wctx context.Context, id, start, end int) error {
			workerBuf := workBuf[id*perWorker : (id+1)*perWorker]
			for c := start; c < end; c++ {
				data := planes[c]
				for step := range splitStep {
					if err := wctx.Err(); err != nil {
						return err
					}
					b := stages[levels-1-step]
					cw, ch := b.Dx(), b.Dy()
					if cw == 0 || ch == 0 {
						continue
					}
					originX, originY := b.Min.X, b.Min.Y
					if cw > 1 || originX&1 != 0 {
						lowCountX := (cw + 1 - (originX & 1)) / 2
						if isI32 && cw >= 10 && perWorker >= 4*lowCountX {
							d32 := any(data).([]int32)
							loBuf := any(workerBuf).([]int32)[:4*lowCountX]
							s32 := any(workerBuf).([]int32)[:cw]
							y := 0
							for ; y+4 <= ch; y += 4 {
								simdWaveletRows53Inverse4I32(d32[y*stride:], stride, cw, originX, loBuf)
							}
							for ; y < ch; y++ {
								row := d32[y*stride : y*stride+cw]
								if cw >= 16 {
									waveletRow53InverseI32(row, s32, originX)
									continue
								}
								waveletUnpack(s32, row, originX)
								wavelet53InverseInto(row, s32, originX)
							}
						} else if isI32 && cw >= 16 {
							d32 := any(data).([]int32)
							s32 := any(workerBuf).([]int32)[:cw]
							for y := range ch {
								waveletRow53InverseI32(d32[y*stride:y*stride+cw], s32, originX)
							}
						} else {
							scratch := workerBuf[:cw]
							for y := range ch {
								row := data[y*stride : y*stride+cw]
								if cw == 1 {
									wavelet53Inverse(row, originX)
									continue
								}
								waveletUnpack(scratch, row, originX)
								wavelet53InverseInto(row, scratch, originX)
							}
						}
					}
					if ch == 1 {
						if originY&1 != 0 {
							for x := range cw {
								wavelet53Inverse(data[x:x+1], originY)
							}
						}
						continue
					}
					even := originY & 1
					odd := 1 - even
					lowCount := (ch + 1 - even) / 2
					if isI32 {
						d32 := any(data).([]int32)
						blk32 := any(workerBuf).([]int32)[:strip*ch]
						for x0 := 0; x0 < cw; x0 += strip {
							cols := min(strip, cw-x0)
							liftCols53StripInverseI32(d32[x0:], stride, blk32, cols, ch, originY)
						}
						continue
					}
					block := workerBuf[:strip*ch]
					for x0 := 0; x0 < cw; x0 += strip {
						cols := min(strip, cw-x0)
						for y := range lowCount {
							dstY := 2*y + even
							copy(block[dstY*cols:(dstY+1)*cols], data[y*stride+x0:y*stride+x0+cols])
						}
						for y := lowCount; y < ch; y++ {
							dstY := 2*(y-lowCount) + odd
							copy(block[dstY*cols:(dstY+1)*cols], data[y*stride+x0:y*stride+x0+cols])
						}
						liftCols53RowMajorI64(any(block).([]int64), cols, cols, ch, originY, true)
						for y := range ch {
							copy(data[y*stride+x0:y*stride+x0+cols], block[y*cols:(y+1)*cols])
						}
					}
				}
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	for step := splitStep; step < levels; step++ {
		b := stages[levels-1-step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(count)*uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		originX, originY := b.Min.X, b.Min.Y
		if cw > 1 || originX&1 != 0 {
			totalRows := count * ch
			active := min(stageWorkers, max(1, totalRows/4))
			lowCountX := (cw + 1 - (originX & 1)) / 2
			if isI32 && cw >= 10 && perWorker >= 4*lowCountX {
				w32 := any(workBuf).([]int32)
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					loBuf := w32[id*perWorker : id*perWorker+4*lowCountX]
					scratch := w32[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						d32 := any(planes[c]).([]int32)
						k := 0
						for ; k+4 <= take; k += 4 {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							simdWaveletRows53Inverse4I32(d32[(y+k)*stride:], stride, cw, originX, loBuf)
						}
						for ; k < take; k++ {
							if err := wctx.Err(); err != nil {
								return err
							}
							row := d32[(y+k)*stride : (y+k)*stride+cw]
							if cw >= 16 {
								waveletRow53InverseI32(row, scratch, originX)
								continue
							}
							waveletUnpack(scratch, row, originX)
							wavelet53InverseInto(row, scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if isI32 && cw >= 16 {
				w32 := any(workBuf).([]int32)
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					scratch := w32[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						d32 := any(planes[c]).([]int32)
						for k := range take {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							rowY := y + k
							waveletRow53InverseI32(d32[rowY*stride:rowY*stride+cw], scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+cw]
				c, y := start/ch, start%ch
				for rem := end - start; rem > 0; {
					take := min(rem, ch-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						row := data[rowY*stride : rowY*stride+cw]
						if cw == 1 {
							wavelet53Inverse(row, originX)
							continue
						}
						waveletUnpack(scratch, row, originX)
						wavelet53InverseInto(row, scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
		if ch == 1 {
			if originY&1 != 0 {
				for c := range count {
					data := planes[c]
					for x := range cw {
						if x&1023 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						wavelet53Inverse(data[x:x+1], originY)
					}
				}
			}
			continue
		}
		blocks := (cw + strip - 1) / strip
		totalBlocks := count * blocks
		even := originY & 1
		odd := 1 - even
		lowCount := (ch + 1 - even) / 2
		if isI32 {
			w32 := any(workBuf).([]int32)
			if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
				block := w32[id*perWorker : id*perWorker+strip*ch]
				c, blk := start/blocks, start%blocks
				for rem := end - start; rem > 0; {
					take := min(rem, blocks-blk)
					d32 := any(planes[c]).([]int32)
					for k := range take {
						if err := wctx.Err(); err != nil {
							return err
						}
						x0 := (blk + k) * strip
						cols := min(strip, cw-x0)
						liftCols53StripInverseI32(d32[x0:], stride, block, cols, ch, originY)
					}
					rem -= take
					c++
					blk = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
			continue
		}
		if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*ch]
			c, blk := start/blocks, start%blocks
			for rem := end - start; rem > 0; {
				take := min(rem, blocks-blk)
				data := planes[c]
				for k := range take {
					if err := wctx.Err(); err != nil {
						return err
					}
					x0 := (blk + k) * strip
					cols := min(strip, cw-x0)
					for y := range lowCount {
						dstY := 2*y + even
						copy(block[dstY*cols:(dstY+1)*cols], data[y*stride+x0:y*stride+x0+cols])
					}
					for y := lowCount; y < ch; y++ {
						dstY := 2*(y-lowCount) + odd
						copy(block[dstY*cols:(dstY+1)*cols], data[y*stride+x0:y*stride+x0+cols])
					}
					liftCols53RowMajorI64(any(block).([]int64), cols, cols, ch, originY, true)
					for y := range ch {
						copy(data[y*stride+x0:y*stride+x0+cols], block[y*cols:(y+1)*cols])
					}
				}
				rem -= take
				c++
				blk = 0
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97F32MultiWithPool 合并同构多分量float32二维多级9/7逆变换，低级跨分量零级间屏障并行、高级合并行列条带并行
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, planes 同构多分量样本切片组, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97F32MultiWithPool(ctx context.Context, pool *waveletPool, planes [][]float32, stride int, bounds image.Rectangle, levels int, workers int) error {
	count := len(planes)
	if count == 0 {
		return ctx.Err()
	}
	if count == 1 {
		return transformWavelet97F32WithPool(ctx, pool, planes[0], stride, bounds, levels, workers)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataLen := len(planes[0])
	for c := 1; c < count; c++ {
		if len(planes[c]) != dataLen {
			return FormatError("wavelet buffer size")
		}
	}
	nWorkers, strip, perWorker, stages, err := planWaveletMulti(count, dataLen, stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat32Slice(nWorkers*perWorker, false)
	defer releaseFloat32Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	splitStep := 0
	if nWorkers >= 2 {
		for splitStep < levels {
			b := stages[levels-1-splitStep]
			if uint64(b.Dx())*uint64(b.Dy()) >= waveletParallelSamples {
				break
			}
			splitStep++
		}
	}
	if splitStep > 0 {
		if err := pool.dispatchPure(ctx, min(nWorkers, count), count, func(wctx context.Context, id, start, end int) error {
			workerBuf := workBuf[id*perWorker : (id+1)*perWorker]
			for c := start; c < end; c++ {
				data := planes[c]
				for step := range splitStep {
					if err := wctx.Err(); err != nil {
						return err
					}
					b := stages[levels-1-step]
					cw, ch := b.Dx(), b.Dy()
					if cw == 0 || ch == 0 {
						continue
					}
					originX, originY := b.Min.X, b.Min.Y
					evenX := originX & 1
					if cw > 1 || evenX != 0 {
						scratch := workerBuf[:cw]
						if cw >= 16 {
							for y := range ch {
								waveletRow97InverseF32(data[y*stride:y*stride+cw], scratch, originX)
							}
						} else {
							for y := range ch {
								row := data[y*stride : y*stride+cw]
								if cw == 1 {
									wavelet97InverseF32(row, originX)
									continue
								}
								waveletUnpackScale97F32(scratch, row, originX)
								lift97PairIntoF32(scratch, scratch, evenX, -liftDelta32, -liftGamma32)
								lift97PairIntoF32(row, scratch, evenX, -liftBeta32, -liftAlpha32)
							}
						}
					}
					if ch == 1 {
						if originY&1 != 0 {
							for x := range cw {
								data[x] *= 0.5
							}
						}
						continue
					}
					block := workerBuf[:strip*ch]
					for x0 := 0; x0 < cw; x0 += strip {
						cols := min(strip, cw-x0)
						liftCols97StripInverseF32(data[x0:], stride, block, cols, ch, originY)
					}
				}
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	for step := splitStep; step < levels; step++ {
		b := stages[levels-1-step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(count)*uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		originX, originY := b.Min.X, b.Min.Y
		evenX := originX & 1
		if cw > 1 || evenX != 0 {
			totalRows := count * ch
			active := min(stageWorkers, max(1, totalRows/4))
			if cw >= 16 {
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					scratch := workBuf[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						data := planes[c]
						for k := range take {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							rowY := y + k
							waveletRow97InverseF32(data[rowY*stride:rowY*stride+cw], scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+cw]
				c, y := start/ch, start%ch
				for rem := end - start; rem > 0; {
					take := min(rem, ch-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						row := data[rowY*stride : rowY*stride+cw]
						if cw == 1 {
							wavelet97InverseF32(row, originX)
							continue
						}
						waveletUnpackScale97F32(scratch, row, originX)
						lift97PairIntoF32(scratch, scratch, evenX, -liftDelta32, -liftGamma32)
						lift97PairIntoF32(row, scratch, evenX, -liftBeta32, -liftAlpha32)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
		if ch == 1 {
			if originY&1 != 0 {
				for c := range count {
					data := planes[c]
					for x := range cw {
						if x&1023 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						data[x] *= 0.5
					}
				}
			}
			continue
		}
		blocks := (cw + strip - 1) / strip
		totalBlocks := count * blocks
		if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*ch]
			c, blk := start/blocks, start%blocks
			for rem := end - start; rem > 0; {
				take := min(rem, blocks-blk)
				data := planes[c]
				for k := range take {
					if err := wctx.Err(); err != nil {
						return err
					}
					x0 := (blk + k) * strip
					cols := min(strip, cw-x0)
					liftCols97StripInverseF32(data[x0:], stride, block, cols, ch, originY)
				}
				rem -= take
				c++
				blk = 0
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97MultiWithPool 合并同构多分量float64二维多级9/7逆变换，低级跨分量零级间屏障并行、高级合并行列条带并行
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, planes 同构多分量样本切片组, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97MultiWithPool(ctx context.Context, pool *waveletPool, planes [][]float64, stride int, bounds image.Rectangle, levels int, workers int) error {
	count := len(planes)
	if count == 0 {
		return ctx.Err()
	}
	if count == 1 {
		return transformWavelet97WithPool(ctx, pool, planes[0], stride, bounds, levels, true, workers)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataLen := len(planes[0])
	for c := 1; c < count; c++ {
		if len(planes[c]) != dataLen {
			return FormatError("wavelet buffer size")
		}
	}
	nWorkers, strip, perWorker, stages, err := planWaveletMulti(count, dataLen, stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat64Slice(nWorkers*perWorker, false)
	defer releaseFloat64Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	splitStep := 0
	if nWorkers >= 2 {
		for splitStep < levels {
			b := stages[levels-1-splitStep]
			if uint64(b.Dx())*uint64(b.Dy()) >= waveletParallelSamples {
				break
			}
			splitStep++
		}
	}
	if splitStep > 0 {
		if err := pool.dispatchPure(ctx, min(nWorkers, count), count, func(wctx context.Context, id, start, end int) error {
			workerBuf := workBuf[id*perWorker : (id+1)*perWorker]
			for c := start; c < end; c++ {
				data := planes[c]
				for step := range splitStep {
					if err := wctx.Err(); err != nil {
						return err
					}
					b := stages[levels-1-step]
					cw, ch := b.Dx(), b.Dy()
					if cw == 0 || ch == 0 {
						continue
					}
					originX, originY := b.Min.X, b.Min.Y
					evenX := originX & 1
					if cw > 1 || evenX != 0 {
						scratch := workerBuf[:cw]
						if cw >= 8 {
							for y := range ch {
								waveletRow97InverseF64(data[y*stride:y*stride+cw], scratch, originX)
							}
						} else {
							for y := range ch {
								row := data[y*stride : y*stride+cw]
								if cw == 1 {
									wavelet97Inverse(row, originX)
									continue
								}
								waveletUnpackScale97(scratch, row, originX)
								lift97PairInto(scratch, scratch, evenX, -liftDelta, -liftGamma)
								lift97PairInto(row, scratch, evenX, -liftBeta, -liftAlpha)
							}
						}
					}
					if ch == 1 {
						if originY&1 != 0 {
							for x := range cw {
								wavelet97Inverse(data[x:x+1], originY)
							}
						}
						continue
					}
					block := workerBuf[:strip*ch]
					for x0 := 0; x0 < cw; x0 += strip {
						cols := min(strip, cw-x0)
						liftCols97StripInverseF64(data[x0:], stride, block, cols, ch, originY)
					}
				}
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	for step := splitStep; step < levels; step++ {
		b := stages[levels-1-step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(count)*uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		originX, originY := b.Min.X, b.Min.Y
		evenX := originX & 1
		if cw > 1 || evenX != 0 {
			totalRows := count * ch
			active := min(stageWorkers, max(1, totalRows/4))
			if cw >= 8 {
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					scratch := workBuf[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						data := planes[c]
						for k := range take {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							rowY := y + k
							waveletRow97InverseF64(data[rowY*stride:rowY*stride+cw], scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+cw]
				c, y := start/ch, start%ch
				for rem := end - start; rem > 0; {
					take := min(rem, ch-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						row := data[rowY*stride : rowY*stride+cw]
						if cw == 1 {
							wavelet97Inverse(row, originX)
							continue
						}
						waveletUnpackScale97(scratch, row, originX)
						lift97PairInto(scratch, scratch, evenX, -liftDelta, -liftGamma)
						lift97PairInto(row, scratch, evenX, -liftBeta, -liftAlpha)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
		if ch == 1 {
			if originY&1 != 0 {
				for c := range count {
					data := planes[c]
					for x := range cw {
						if x&1023 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						wavelet97Inverse(data[x:x+1], originY)
					}
				}
			}
			continue
		}
		blocks := (cw + strip - 1) / strip
		totalBlocks := count * blocks
		if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*ch]
			c, blk := start/blocks, start%blocks
			for rem := end - start; rem > 0; {
				take := min(rem, blocks-blk)
				data := planes[c]
				for k := range take {
					if err := wctx.Err(); err != nil {
						return err
					}
					x0 := (blk + k) * strip
					cols := min(strip, cw-x0)
					liftCols97StripInverseF64(data[x0:], stride, block, cols, ch, originY)
				}
				rem -= take
				c++
				blk = 0
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet53ForwardMultiWithPool 合并同构多分量二维多级5/3正变换，高级合并列行条带并行、低级跨分量零级间屏障并行
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, planes 同构多分量样本切片组, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet53ForwardMultiWithPool[T int32 | int64](ctx context.Context, pool *waveletPool, planes [][]T, stride int, bounds image.Rectangle, levels int, workers int) error {
	count := len(planes)
	if count == 0 {
		return ctx.Err()
	}
	if count == 1 {
		return transformWavelet53WithPool(ctx, pool, planes[0], stride, bounds, levels, false, workers)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataLen := len(planes[0])
	for c := 1; c < count; c++ {
		if len(planes[c]) != dataLen {
			return FormatError("wavelet buffer size")
		}
	}
	nWorkers, strip, perWorker, stages, err := planWaveletMulti(count, dataLen, stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireWaveletWork[T](nWorkers * perWorker)
	defer releaseWaveletWork(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	_, isI32 := any(planes[0]).([]int32)
	splitStep := levels
	if nWorkers >= 2 {
		for step := range levels {
			b := stages[step]
			if uint64(b.Dx())*uint64(b.Dy()) < waveletParallelSamples {
				splitStep = step
				break
			}
		}
	}
	for step := range splitStep {
		b := stages[step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(count)*uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		originX, originY := b.Min.X, b.Min.Y
		if ch == 1 {
			if originY&1 != 0 {
				for c := range count {
					data := planes[c]
					for x := range cw {
						if x&1023 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						wavelet53Forward(data[x:x+1], originY)
					}
				}
			}
		} else {
			blocks := (cw + strip - 1) / strip
			totalBlocks := count * blocks
			even := originY & 1
			odd := 1 - even
			lowCount := (ch + 1 - even) / 2
			if isI32 {
				w32 := any(workBuf).([]int32)
				if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
					block := w32[id*perWorker : id*perWorker+strip*ch]
					c, blk := start/blocks, start%blocks
					for rem := end - start; rem > 0; {
						take := min(rem, blocks-blk)
						d32 := any(planes[c]).([]int32)
						for k := range take {
							if err := wctx.Err(); err != nil {
								return err
							}
							x0 := (blk + k) * strip
							cols := min(strip, cw-x0)
							liftCols53StripForwardI32(d32[x0:], stride, block, cols, ch, originY)
						}
						rem -= take
						c++
						blk = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
				block := workBuf[id*perWorker : id*perWorker+strip*ch]
				c, blk := start/blocks, start%blocks
				for rem := end - start; rem > 0; {
					take := min(rem, blocks-blk)
					data := planes[c]
					for k := range take {
						if err := wctx.Err(); err != nil {
							return err
						}
						x0 := (blk + k) * strip
						cols := min(strip, cw-x0)
						for y := range ch {
							copy(block[y*cols:(y+1)*cols], data[y*stride+x0:y*stride+x0+cols])
						}
						liftCols53RowMajorI64(any(block).([]int64), cols, cols, ch, originY, false)
						for y := range lowCount {
							srcY := 2*y + even
							copy(data[y*stride+x0:y*stride+x0+cols], block[srcY*cols:(srcY+1)*cols])
						}
						for y := lowCount; y < ch; y++ {
							srcY := 2*(y-lowCount) + odd
							copy(data[y*stride+x0:y*stride+x0+cols], block[srcY*cols:(srcY+1)*cols])
						}
					}
					rem -= take
					c++
					blk = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
		if cw > 1 || originX&1 != 0 {
			totalRows := count * ch
			active := min(stageWorkers, max(1, totalRows/4))
			highCountX := cw - (cw+1-(originX&1))/2
			if isI32 && cw >= 10 && perWorker >= 4*highCountX {
				w32 := any(workBuf).([]int32)
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					hiBuf := w32[id*perWorker : id*perWorker+4*highCountX]
					scratch := w32[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						d32 := any(planes[c]).([]int32)
						k := 0
						for ; k+4 <= take; k += 4 {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							simdWaveletRows53Forward4I32(d32[(y+k)*stride:], stride, cw, originX, hiBuf)
						}
						for ; k < take; k++ {
							if err := wctx.Err(); err != nil {
								return err
							}
							row := d32[(y+k)*stride : (y+k)*stride+cw]
							if cw >= 16 {
								waveletRow53ForwardI32(row, scratch, originX)
								continue
							}
							wavelet53ForwardInto(scratch, row, originX)
							waveletRepack(row, scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if isI32 && cw >= 16 {
				w32 := any(workBuf).([]int32)
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					scratch := w32[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						d32 := any(planes[c]).([]int32)
						for k := range take {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							rowY := y + k
							waveletRow53ForwardI32(d32[rowY*stride:rowY*stride+cw], scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+cw]
				c, y := start/ch, start%ch
				for rem := end - start; rem > 0; {
					take := min(rem, ch-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						row := data[rowY*stride : rowY*stride+cw]
						if cw == 1 {
							wavelet53Forward(row, originX)
							continue
						}
						wavelet53ForwardInto(scratch, row, originX)
						waveletRepack(row, scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
	}
	if splitStep < levels {
		if err := pool.dispatchPure(ctx, min(nWorkers, count), count, func(wctx context.Context, id, start, end int) error {
			workerBuf := workBuf[id*perWorker : (id+1)*perWorker]
			for c := start; c < end; c++ {
				data := planes[c]
				for step := splitStep; step < levels; step++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					b := stages[step]
					cw, ch := b.Dx(), b.Dy()
					if cw == 0 || ch == 0 {
						continue
					}
					originX, originY := b.Min.X, b.Min.Y
					if ch == 1 {
						if originY&1 != 0 {
							for x := range cw {
								wavelet53Forward(data[x:x+1], originY)
							}
						}
					} else if isI32 {
						d32 := any(data).([]int32)
						blk32 := any(workerBuf).([]int32)[:strip*ch]
						for x0 := 0; x0 < cw; x0 += strip {
							cols := min(strip, cw-x0)
							liftCols53StripForwardI32(d32[x0:], stride, blk32, cols, ch, originY)
						}
					} else {
						even := originY & 1
						odd := 1 - even
						lowCount := (ch + 1 - even) / 2
						block := workerBuf[:strip*ch]
						for x0 := 0; x0 < cw; x0 += strip {
							cols := min(strip, cw-x0)
							for y := range ch {
								copy(block[y*cols:(y+1)*cols], data[y*stride+x0:y*stride+x0+cols])
							}
							liftCols53RowMajorI64(any(block).([]int64), cols, cols, ch, originY, false)
							for y := range lowCount {
								srcY := 2*y + even
								copy(data[y*stride+x0:y*stride+x0+cols], block[srcY*cols:(srcY+1)*cols])
							}
							for y := lowCount; y < ch; y++ {
								srcY := 2*(y-lowCount) + odd
								copy(data[y*stride+x0:y*stride+x0+cols], block[srcY*cols:(srcY+1)*cols])
							}
						}
					}
					if cw > 1 || originX&1 != 0 {
						highCountX := cw - (cw+1-(originX&1))/2
						if isI32 && cw >= 10 && perWorker >= 4*highCountX {
							d32 := any(data).([]int32)
							hiBuf := any(workerBuf).([]int32)[:4*highCountX]
							s32 := any(workerBuf).([]int32)[:cw]
							y := 0
							for ; y+4 <= ch; y += 4 {
								simdWaveletRows53Forward4I32(d32[y*stride:], stride, cw, originX, hiBuf)
							}
							for ; y < ch; y++ {
								row := d32[y*stride : y*stride+cw]
								if cw >= 16 {
									waveletRow53ForwardI32(row, s32, originX)
									continue
								}
								wavelet53ForwardInto(s32, row, originX)
								waveletRepack(row, s32, originX)
							}
						} else if isI32 && cw >= 16 {
							d32 := any(data).([]int32)
							s32 := any(workerBuf).([]int32)[:cw]
							for y := range ch {
								waveletRow53ForwardI32(d32[y*stride:y*stride+cw], s32, originX)
							}
						} else {
							scratch := workerBuf[:cw]
							for y := range ch {
								row := data[y*stride : y*stride+cw]
								if cw == 1 {
									wavelet53Forward(row, originX)
									continue
								}
								wavelet53ForwardInto(scratch, row, originX)
								waveletRepack(row, scratch, originX)
							}
						}
					}
				}
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97ForwardMultiWithPool 合并同构多分量float64二维多级9/7正变换，高级合并列行条带并行、低级跨分量零级间屏障并行
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, planes 同构多分量样本切片组, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97ForwardMultiWithPool(ctx context.Context, pool *waveletPool, planes [][]float64, stride int, bounds image.Rectangle, levels int, workers int) error {
	count := len(planes)
	if count == 0 {
		return ctx.Err()
	}
	if count == 1 {
		return transformWavelet97WithPool(ctx, pool, planes[0], stride, bounds, levels, false, workers)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataLen := len(planes[0])
	for c := 1; c < count; c++ {
		if len(planes[c]) != dataLen {
			return FormatError("wavelet buffer size")
		}
	}
	nWorkers, strip, perWorker, stages, err := planWaveletMulti(count, dataLen, stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat64Slice(nWorkers*perWorker, false)
	defer releaseFloat64Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	splitStep := levels
	if nWorkers >= 2 {
		for step := range levels {
			b := stages[step]
			if uint64(b.Dx())*uint64(b.Dy()) < waveletParallelSamples {
				splitStep = step
				break
			}
		}
	}
	for step := range splitStep {
		b := stages[step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(count)*uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		originX, originY := b.Min.X, b.Min.Y
		if ch == 1 {
			if originY&1 != 0 {
				for c := range count {
					data := planes[c]
					for x := range cw {
						if x&1023 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						wavelet97Forward(data[x:x+1], originY)
					}
				}
			}
		} else {
			blocks := (cw + strip - 1) / strip
			totalBlocks := count * blocks
			if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
				block := workBuf[id*perWorker : id*perWorker+strip*ch]
				c, blk := start/blocks, start%blocks
				for rem := end - start; rem > 0; {
					take := min(rem, blocks-blk)
					data := planes[c]
					for k := range take {
						if err := wctx.Err(); err != nil {
							return err
						}
						x0 := (blk + k) * strip
						cols := min(strip, cw-x0)
						liftCols97StripForwardF64(data[x0:], stride, block, cols, ch, originY)
					}
					rem -= take
					c++
					blk = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
		evenX := originX & 1
		oddX := 1 - evenX
		if cw > 1 || evenX != 0 {
			totalRows := count * ch
			active := min(stageWorkers, max(1, totalRows/4))
			if cw >= 8 {
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					scratch := workBuf[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						data := planes[c]
						for k := range take {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							rowY := y + k
							waveletRow97ForwardF64(data[rowY*stride:rowY*stride+cw], scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+cw]
				c, y := start/ch, start%ch
				for rem := end - start; rem > 0; {
					take := min(rem, ch-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						row := data[rowY*stride : rowY*stride+cw]
						if cw == 1 {
							wavelet97Forward(row, originX)
							continue
						}
						lift97PairInto(scratch, row, oddX, liftAlpha, liftBeta)
						lift97PairInto(scratch, scratch, oddX, liftGamma, liftDelta)
						waveletRepackScale97(row, scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
	}
	if splitStep < levels {
		if err := pool.dispatchPure(ctx, min(nWorkers, count), count, func(wctx context.Context, id, start, end int) error {
			workerBuf := workBuf[id*perWorker : (id+1)*perWorker]
			for c := start; c < end; c++ {
				data := planes[c]
				for step := splitStep; step < levels; step++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					b := stages[step]
					cw, ch := b.Dx(), b.Dy()
					if cw == 0 || ch == 0 {
						continue
					}
					originX, originY := b.Min.X, b.Min.Y
					if ch == 1 {
						if originY&1 != 0 {
							for x := range cw {
								wavelet97Forward(data[x:x+1], originY)
							}
						}
					} else {
						block := workerBuf[:strip*ch]
						for x0 := 0; x0 < cw; x0 += strip {
							cols := min(strip, cw-x0)
							liftCols97StripForwardF64(data[x0:], stride, block, cols, ch, originY)
						}
					}
					evenX := originX & 1
					oddX := 1 - evenX
					if cw > 1 || evenX != 0 {
						scratch := workerBuf[:cw]
						if cw >= 8 {
							for y := range ch {
								waveletRow97ForwardF64(data[y*stride:y*stride+cw], scratch, originX)
							}
						} else {
							for y := range ch {
								row := data[y*stride : y*stride+cw]
								if cw == 1 {
									wavelet97Forward(row, originX)
									continue
								}
								lift97PairInto(scratch, row, oddX, liftAlpha, liftBeta)
								lift97PairInto(scratch, scratch, oddX, liftGamma, liftDelta)
								waveletRepackScale97(row, scratch, originX)
							}
						}
					}
				}
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	return nil
}

// transformWavelet97F32ForwardMultiWithPool 合并同构多分量float32二维多级9/7正变换，高级合并列行条带并行、低级跨分量零级间屏障并行
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, planes 同构多分量样本切片组, stride 行跨度, bounds 分量边界, levels 分解级数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97F32ForwardMultiWithPool(ctx context.Context, pool *waveletPool, planes [][]float32, stride int, bounds image.Rectangle, levels int, workers int) error {
	count := len(planes)
	if count == 0 {
		return ctx.Err()
	}
	if count == 1 {
		return transformWavelet97F32ForwardWithPool(ctx, pool, planes[0], stride, bounds, levels, workers)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataLen := len(planes[0])
	for c := 1; c < count; c++ {
		if len(planes[c]) != dataLen {
			return FormatError("wavelet buffer size")
		}
	}
	nWorkers, strip, perWorker, stages, err := planWaveletMulti(count, dataLen, stride, bounds, levels, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat32Slice(nWorkers*perWorker, false)
	defer releaseFloat32Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	splitStep := levels
	if nWorkers >= 2 {
		for step := range levels {
			b := stages[step]
			if uint64(b.Dx())*uint64(b.Dy()) < waveletParallelSamples {
				splitStep = step
				break
			}
		}
	}
	for step := range splitStep {
		b := stages[step]
		cw, ch := b.Dx(), b.Dy()
		if cw == 0 || ch == 0 {
			continue
		}
		stageWorkers := 1
		if nWorkers > 1 && uint64(count)*uint64(cw)*uint64(ch) >= waveletParallelSamples {
			stageWorkers = nWorkers
		}
		originX, originY := b.Min.X, b.Min.Y
		if ch == 1 {
			if originY&1 != 0 {
				for c := range count {
					data := planes[c]
					for x := range cw {
						if x&1023 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						data[x] *= 2
					}
				}
			}
		} else {
			blocks := (cw + strip - 1) / strip
			totalBlocks := count * blocks
			if err := pool.dispatchPure(ctx, min(stageWorkers, totalBlocks), totalBlocks, func(wctx context.Context, id, start, end int) error {
				block := workBuf[id*perWorker : id*perWorker+strip*ch]
				c, blk := start/blocks, start%blocks
				for rem := end - start; rem > 0; {
					take := min(rem, blocks-blk)
					data := planes[c]
					for k := range take {
						if err := wctx.Err(); err != nil {
							return err
						}
						x0 := (blk + k) * strip
						cols := min(strip, cw-x0)
						liftCols97StripForwardF32(data[x0:], stride, block, cols, ch, originY)
					}
					rem -= take
					c++
					blk = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
		evenX := originX & 1
		oddX := 1 - evenX
		if cw > 1 || evenX != 0 {
			totalRows := count * ch
			active := min(stageWorkers, max(1, totalRows/4))
			if cw >= 12 {
				if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
					scratch := workBuf[id*perWorker : id*perWorker+cw]
					c, y := start/ch, start%ch
					for rem := end - start; rem > 0; {
						take := min(rem, ch-y)
						data := planes[c]
						for k := range take {
							if k&31 == 0 {
								if err := wctx.Err(); err != nil {
									return err
								}
							}
							rowY := y + k
							waveletRow97ForwardF32(data[rowY*stride:rowY*stride+cw], scratch, originX)
						}
						rem -= take
						c++
						y = 0
					}
					return wctx.Err()
				}); err != nil {
					return err
				}
			} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+cw]
				c, y := start/ch, start%ch
				for rem := end - start; rem > 0; {
					take := min(rem, ch-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						row := data[rowY*stride : rowY*stride+cw]
						if cw == 1 {
							wavelet97ForwardF32(row, originX)
							continue
						}
						lift97PairIntoF32(scratch, row, oddX, liftAlpha32, liftBeta32)
						lift97PairIntoF32(scratch, scratch, oddX, liftGamma32, liftDelta32)
						waveletRepackScale97F32(row, scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		}
	}
	if splitStep < levels {
		if err := pool.dispatchPure(ctx, min(nWorkers, count), count, func(wctx context.Context, id, start, end int) error {
			workerBuf := workBuf[id*perWorker : (id+1)*perWorker]
			for c := start; c < end; c++ {
				data := planes[c]
				for step := splitStep; step < levels; step++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					b := stages[step]
					cw, ch := b.Dx(), b.Dy()
					if cw == 0 || ch == 0 {
						continue
					}
					originX, originY := b.Min.X, b.Min.Y
					if ch == 1 {
						if originY&1 != 0 {
							for x := range cw {
								data[x] *= 2
							}
						}
					} else {
						block := workerBuf[:strip*ch]
						for x0 := 0; x0 < cw; x0 += strip {
							cols := min(strip, cw-x0)
							liftCols97StripForwardF32(data[x0:], stride, block, cols, ch, originY)
						}
					}
					evenX := originX & 1
					oddX := 1 - evenX
					if cw > 1 || evenX != 0 {
						scratch := workerBuf[:cw]
						if cw >= 12 {
							for y := range ch {
								waveletRow97ForwardF32(data[y*stride:y*stride+cw], scratch, originX)
							}
						} else {
							for y := range ch {
								row := data[y*stride : y*stride+cw]
								if cw == 1 {
									wavelet97ForwardF32(row, originX)
									continue
								}
								lift97PairIntoF32(scratch, row, oddX, liftAlpha32, liftBeta32)
								lift97PairIntoF32(scratch, scratch, oddX, liftGamma32, liftDelta32)
								waveletRepackScale97F32(row, scratch, originX)
							}
						}
					}
				}
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	return nil
}

// waveletRows53 原位执行5/3分解级的全部行变换，int32逆变换路径走AVX2/NEON分离高低频SIMD
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, workers 并发数
// 返回: error 错误信息
func waveletRows53[T int32 | int64](ctx context.Context, pool *waveletPool, data []T, stride int, bounds image.Rectangle, inverse bool, workBuf []T, perWorker, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	if w == 1 && bounds.Min.X&1 == 0 {
		return ctx.Err()
	}
	active := min(workers, max(1, h/4))
	originX := bounds.Min.X
	if inverse {
		lowCount := (w + 1 - (originX & 1)) / 2
		if d32, ok := any(data).([]int32); ok && w >= 10 && perWorker >= 4*lowCount {
			w32 := any(workBuf).([]int32)
			return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				loBuf := w32[id*perWorker : id*perWorker+4*lowCount]
				scratch := w32[id*perWorker : id*perWorker+w]
				y := start
				for ; y+4 <= end; y += 4 {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					simdWaveletRows53Inverse4I32(d32[y*stride:], stride, w, originX, loBuf)
				}
				for ; y < end; y++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					row := d32[y*stride : y*stride+w]
					if w >= 16 {
						waveletRow53InverseI32(row, scratch, originX)
						continue
					}
					waveletUnpack(scratch, row, originX)
					wavelet53InverseInto(row, scratch, originX)
				}
				return wctx.Err()
			})
		}
		highCount := w - (w+1-(originX&1))/2
		if d32, ok := any(data).([]int32); ok && w >= 10 && perWorker >= 4*highCount {
			w32 := any(workBuf).([]int32)
			return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				hiBuf := w32[id*perWorker : id*perWorker+4*highCount]
				scratch := w32[id*perWorker : id*perWorker+w]
				y := start
				for ; y+4 <= end; y += 4 {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					simdWaveletRows53Forward4I32(d32[y*stride:], stride, w, originX, hiBuf)
				}
				for ; y < end; y++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					row := d32[y*stride : y*stride+w]
					if w >= 16 {
						waveletRow53ForwardI32(row, scratch, originX)
						continue
					}
					wavelet53ForwardInto(scratch, row, originX)
					waveletRepack(row, scratch, originX)
				}
				return wctx.Err()
			})
		}
		if d32, ok := any(data).([]int32); ok && w >= 16 {
			w32 := any(workBuf).([]int32)
			return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				scratch := w32[id*perWorker : id*perWorker+w]
				for y := start; y < end; y++ {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					waveletRow53InverseI32(d32[y*stride:y*stride+w], scratch, originX)
				}
				return wctx.Err()
			})
		}
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			scratch := workBuf[id*perWorker : id*perWorker+w]
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				row := data[y*stride : y*stride+w]
				if w == 1 {
					wavelet53Inverse(row, originX)
					continue
				}
				waveletUnpack(scratch, row, originX)
				wavelet53InverseInto(row, scratch, originX)
			}
			return wctx.Err()
		})
	}
	highCount := w - (w+1-(originX&1))/2
	if d32, ok := any(data).([]int32); ok && w >= 10 && perWorker >= 4*highCount {
		w32 := any(workBuf).([]int32)
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			hiBuf := w32[id*perWorker : id*perWorker+4*highCount]
			scratch := w32[id*perWorker : id*perWorker+w]
			y := start
			for ; y+4 <= end; y += 4 {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				simdWaveletRows53Forward4I32(d32[y*stride:], stride, w, originX, hiBuf)
			}
			for ; y < end; y++ {
				if err := wctx.Err(); err != nil {
					return err
				}
				row := d32[y*stride : y*stride+w]
				if w >= 16 {
					waveletRow53ForwardI32(row, scratch, originX)
					continue
				}
				wavelet53ForwardInto(scratch, row, originX)
				waveletRepack(row, scratch, originX)
			}
			return wctx.Err()
		})
	}
	if d32, ok := any(data).([]int32); ok && w >= 16 {
		w32 := any(workBuf).([]int32)
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			scratch := w32[id*perWorker : id*perWorker+w]
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				waveletRow53ForwardI32(d32[y*stride:y*stride+w], scratch, originX)
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
		scratch := workBuf[id*perWorker : id*perWorker+w]
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			row := data[y*stride : y*stride+w]
			if w == 1 {
				wavelet53Forward(row, originX)
				continue
			}
			wavelet53ForwardInto(scratch, row, originX)
			waveletRepack(row, scratch, originX)
		}
		return wctx.Err()
	})
}

// liftCols53StripInverseI32 对单列条带执行去双拷贝的5/3垂直逆提升，仅用低频半缓冲并融合写回主平面
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 长度不小于lowCount*cols的工作缓冲, cols 当前条带列数, h 行数, originY 纵轴起点
func liftCols53StripInverseI32(data []int32, stride int, block []int32, cols, h, originY int) {
	even := originY & 1
	lowCount := (h + 1 - even) / 2
	highCount := h - lowCount
	if even == 0 {
		h0 := data[lowCount*stride : lowCount*stride+cols]
		simdLift53InvPredictOutRowI32(block[:cols], data[:cols], h0, h0)
		for y := 1; y < highCount; y++ {
			loRow := data[y*stride : y*stride+cols]
			hPrev := data[(lowCount+y-1)*stride : (lowCount+y-1)*stride+cols]
			hCur := data[(lowCount+y)*stride : (lowCount+y)*stride+cols]
			simdLift53InvPredictOutRowI32(block[y*cols:(y+1)*cols], loRow, hPrev, hCur)
		}
		if lowCount > highCount {
			loLast := data[(lowCount-1)*stride : (lowCount-1)*stride+cols]
			hLast := data[(h-1)*stride : (h-1)*stride+cols]
			simdLift53InvPredictOutRowI32(block[(lowCount-1)*cols:lowCount*cols], loLast, hLast, hLast)
		}
		pairs := lowCount - 1
		for j := range pairs {
			hiSrc := data[(lowCount+j)*stride : (lowCount+j)*stride+cols]
			hiDst := data[(2*j+1)*stride : (2*j+1)*stride+cols]
			loA := block[j*cols : (j+1)*cols]
			loB := block[(j+1)*cols : (j+2)*cols]
			simdLift53InvUpdateOutRowI32(hiDst, hiSrc, loA, loB)
			copy(data[2*j*stride:2*j*stride+cols], loA)
		}
		if lowCount == highCount {
			loLast := block[(lowCount-1)*cols : lowCount*cols]
			hiLast := data[(h-1)*stride : (h-1)*stride+cols]
			simdLift53InvUpdateRowI32(hiLast, loLast, loLast)
			copy(data[(h-2)*stride:(h-2)*stride+cols], loLast)
		} else {
			copy(data[(h-1)*stride:(h-1)*stride+cols], block[(lowCount-1)*cols:lowCount*cols])
		}
		return
	}
	mid := highCount - 1
	for y := range mid {
		loRow := data[y*stride : y*stride+cols]
		hA := data[(lowCount+y)*stride : (lowCount+y)*stride+cols]
		hB := data[(lowCount+y+1)*stride : (lowCount+y+1)*stride+cols]
		simdLift53InvPredictOutRowI32(block[y*cols:(y+1)*cols], loRow, hA, hB)
	}
	if highCount == lowCount {
		loLast := data[(lowCount-1)*stride : (lowCount-1)*stride+cols]
		hLast := data[(h-1)*stride : (h-1)*stride+cols]
		simdLift53InvPredictOutRowI32(block[(lowCount-1)*cols:lowCount*cols], loLast, hLast, hLast)
	}
	lo0 := block[:cols]
	hi0Src := data[lowCount*stride : lowCount*stride+cols]
	simdLift53InvUpdateOutRowI32(data[:cols], hi0Src, lo0, lo0)
	for j := 1; j < lowCount; j++ {
		hiSrc := data[(lowCount+j)*stride : (lowCount+j)*stride+cols]
		hiDst := data[2*j*stride : 2*j*stride+cols]
		loPrev := block[(j-1)*cols : j*cols]
		loCur := block[j*cols : (j+1)*cols]
		simdLift53InvUpdateOutRowI32(hiDst, hiSrc, loPrev, loCur)
		copy(data[(2*j-1)*stride:(2*j-1)*stride+cols], loPrev)
	}
	loLast := block[(lowCount-1)*cols : lowCount*cols]
	if highCount > lowCount {
		hiLast := data[(h-1)*stride : (h-1)*stride+cols]
		simdLift53InvUpdateRowI32(hiLast, loLast, loLast)
		copy(data[(h-2)*stride:(h-2)*stride+cols], loLast)
	} else {
		copy(data[(h-1)*stride:(h-1)*stride+cols], loLast)
	}
}

// liftCols53StripForwardI32 对单列条带执行去双拷贝的5/3垂直正提升，仅用高频半缓冲并原地写回低频
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 长度不小于highCount*cols的工作缓冲, cols 当前条带列数, h 行数, originY 纵轴起点
func liftCols53StripForwardI32(data []int32, stride int, block []int32, cols, h, originY int) {
	even := originY & 1
	lowCount := (h + 1 - even) / 2
	highCount := h - lowCount
	if even == 0 {
		pairs := lowCount - 1
		for j := range pairs {
			hiSrc := data[(2*j+1)*stride : (2*j+1)*stride+cols]
			loA := data[2*j*stride : 2*j*stride+cols]
			loB := data[(2*j+2)*stride : (2*j+2)*stride+cols]
			simdLift53FwdPredictOutRowI32(block[j*cols:(j+1)*cols], hiSrc, loA, loB)
		}
		if lowCount == highCount {
			hiLast := data[(h-1)*stride : (h-1)*stride+cols]
			loLast := data[(h-2)*stride : (h-2)*stride+cols]
			simdLift53FwdPredictOutRowI32(block[(highCount-1)*cols:highCount*cols], hiLast, loLast, loLast)
		}
		h0 := block[:cols]
		simdLift53FwdUpdateRowI32(data[:cols], h0, h0)
		for j := 1; j < highCount; j++ {
			loSrc := data[2*j*stride : 2*j*stride+cols]
			loDst := data[j*stride : j*stride+cols]
			simdLift53FwdUpdateOutRowI32(loDst, loSrc, block[(j-1)*cols:j*cols], block[j*cols:(j+1)*cols])
		}
		if lowCount > highCount {
			loSrc := data[(h-1)*stride : (h-1)*stride+cols]
			loDst := data[(lowCount-1)*stride : (lowCount-1)*stride+cols]
			hLast := block[(highCount-1)*cols : highCount*cols]
			simdLift53FwdUpdateOutRowI32(loDst, loSrc, hLast, hLast)
		}
		for j := range highCount {
			copy(data[(lowCount+j)*stride:(lowCount+j)*stride+cols], block[j*cols:(j+1)*cols])
		}
		return
	}
	lo0 := data[stride : stride+cols]
	simdLift53FwdPredictOutRowI32(block[:cols], data[:cols], lo0, lo0)
	for j := 1; j < lowCount; j++ {
		hiSrc := data[2*j*stride : 2*j*stride+cols]
		loPrev := data[(2*j-1)*stride : (2*j-1)*stride+cols]
		loCur := data[(2*j+1)*stride : (2*j+1)*stride+cols]
		simdLift53FwdPredictOutRowI32(block[j*cols:(j+1)*cols], hiSrc, loPrev, loCur)
	}
	if highCount > lowCount {
		hiLast := data[(h-1)*stride : (h-1)*stride+cols]
		loLast := data[(h-2)*stride : (h-2)*stride+cols]
		simdLift53FwdPredictOutRowI32(block[(highCount-1)*cols:highCount*cols], hiLast, loLast, loLast)
	}
	mid := highCount - 1
	for j := range mid {
		loSrc := data[(2*j+1)*stride : (2*j+1)*stride+cols]
		loDst := data[j*stride : j*stride+cols]
		simdLift53FwdUpdateOutRowI32(loDst, loSrc, block[j*cols:(j+1)*cols], block[(j+1)*cols:(j+2)*cols])
	}
	if highCount == lowCount {
		loSrc := data[(h-1)*stride : (h-1)*stride+cols]
		loDst := data[(lowCount-1)*stride : (lowCount-1)*stride+cols]
		hLast := block[(highCount-1)*cols : highCount*cols]
		simdLift53FwdUpdateOutRowI32(loDst, loSrc, hLast, hLast)
	}
	for j := range highCount {
		copy(data[(lowCount+j)*stride:(lowCount+j)*stride+cols], block[j*cols:(j+1)*cols])
	}
}

// waveletCols53 采用行主序连续垂直提升执行5/3垂直变换，int32路径去双拷贝并走AVX2/NEON SIMD
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, strip 行主序分块列数, workers 并发数
// 返回: error 错误信息
func waveletCols53[T int32 | int64](ctx context.Context, pool *waveletPool, data []T, stride int, bounds image.Rectangle, inverse bool, workBuf []T, perWorker, strip, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	originY := bounds.Min.Y
	if h == 1 {
		if originY&1 == 0 {
			return ctx.Err()
		}
		for x := range w {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if inverse {
				wavelet53Inverse(data[x:x+1], originY)
			} else {
				wavelet53Forward(data[x:x+1], originY)
			}
		}
		return ctx.Err()
	}
	blocks := (w + strip - 1) / strip
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	if inverse {
		if d32, ok := any(data).([]int32); ok {
			w32 := any(workBuf).([]int32)
			return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
				block := w32[id*perWorker : id*perWorker+strip*h]
				for blk := start; blk < end; blk++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					x0 := blk * strip
					cols := min(strip, w-x0)
					liftCols53StripInverseI32(d32[x0:], stride, block, cols, h, originY)
				}
				return wctx.Err()
			})
		}
		return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*h]
			for blk := start; blk < end; blk++ {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := blk * strip
				cols := min(strip, w-x0)
				for y := range lowCount {
					dstY := 2*y + even
					copy(block[dstY*cols:(dstY+1)*cols], data[y*stride+x0:y*stride+x0+cols])
				}
				for y := lowCount; y < h; y++ {
					dstY := 2*(y-lowCount) + odd
					copy(block[dstY*cols:(dstY+1)*cols], data[y*stride+x0:y*stride+x0+cols])
				}
				liftCols53RowMajorI64(any(block).([]int64), cols, cols, h, originY, true)
				for y := range h {
					copy(data[y*stride+x0:y*stride+x0+cols], block[y*cols:(y+1)*cols])
				}
			}
			return wctx.Err()
		})
	}
	if d32, ok := any(data).([]int32); ok {
		w32 := any(workBuf).([]int32)
		return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
			block := w32[id*perWorker : id*perWorker+strip*h]
			for blk := start; blk < end; blk++ {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := blk * strip
				cols := min(strip, w-x0)
				liftCols53StripForwardI32(d32[x0:], stride, block, cols, h, originY)
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+strip*h]
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * strip
			cols := min(strip, w-x0)
			for y := range h {
				copy(block[y*cols:(y+1)*cols], data[y*stride+x0:y*stride+x0+cols])
			}
			liftCols53RowMajorI64(any(block).([]int64), cols, cols, h, originY, false)
			for y := range lowCount {
				srcY := 2*y + even
				copy(data[y*stride+x0:y*stride+x0+cols], block[srcY*cols:(srcY+1)*cols])
			}
			for y := lowCount; y < h; y++ {
				srcY := 2*(y-lowCount) + odd
				copy(data[y*stride+x0:y*stride+x0+cols], block[srcY*cols:(srcY+1)*cols])
			}
		}
		return wctx.Err()
	})
}

// waveletRows97 原位执行9/7分解级的全部行变换，逆变换走AVX2/NEON分离高低频SIMD
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, workers 并发数
// 返回: error 错误信息
func waveletRows97(ctx context.Context, pool *waveletPool, data []float64, stride int, bounds image.Rectangle, inverse bool, workBuf []float64, perWorker, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	if w == 1 && bounds.Min.X&1 == 0 {
		return ctx.Err()
	}
	active := min(workers, max(1, h/4))
	originX := bounds.Min.X
	even := originX & 1
	odd := 1 - even
	if inverse {
		if w >= 8 {
			return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				scratch := workBuf[id*perWorker : id*perWorker+w]
				for y := start; y < end; y++ {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					waveletRow97InverseF64(data[y*stride:y*stride+w], scratch, originX)
				}
				return wctx.Err()
			})
		}
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			scratch := workBuf[id*perWorker : id*perWorker+w]
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				row := data[y*stride : y*stride+w]
				if w == 1 {
					wavelet97Inverse(row, originX)
					continue
				}
				waveletUnpackScale97(scratch, row, originX)
				lift97PairInto(scratch, scratch, even, -liftDelta, -liftGamma)
				lift97PairInto(row, scratch, even, -liftBeta, -liftAlpha)
			}
			return wctx.Err()
		})
	}
	if w >= 8 {
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			scratch := workBuf[id*perWorker : id*perWorker+w]
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				waveletRow97ForwardF64(data[y*stride:y*stride+w], scratch, originX)
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
		scratch := workBuf[id*perWorker : id*perWorker+w]
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			row := data[y*stride : y*stride+w]
			if w == 1 {
				wavelet97Forward(row, originX)
				continue
			}
			lift97PairInto(scratch, row, odd, liftAlpha, liftBeta)
			lift97PairInto(scratch, scratch, odd, liftGamma, liftDelta)
			waveletRepackScale97(row, scratch, originX)
		}
		return wctx.Err()
	})
}

// liftCols97StripInverseF64 对单列条带执行单趟L1环缓冲9/7 float64垂直逆提升，仅备份低频半缓冲并融合直写主平面
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 工作缓冲, cols 当前条带列数, h 行数, originY 纵轴起点
func liftCols97StripInverseF64(data []float64, stride int, block []float64, cols, h, originY int) {
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	highCount := h - lowCount
	if h < 12 || cols > 64 {
		for y := range lowCount {
			simdScaleCopyRowF64(block[(2*y+even)*cols:(2*y+even+1)*cols], data[y*stride:y*stride+cols], liftScale)
		}
		for y := lowCount; y < h; y++ {
			simdScaleCopyRowF64(block[(2*(y-lowCount)+odd)*cols:(2*(y-lowCount)+odd+1)*cols], data[y*stride:y*stride+cols], invLiftScale)
		}
		liftCols97PairF64(block, cols, cols, h, even, -liftDelta, -liftGamma)
		liftCols97PairOutF64(data, stride, block, cols, cols, h, even, -liftBeta, -liftAlpha)
		return
	}
	for y := range lowCount {
		copy(block[y*cols:(y+1)*cols], data[y*stride:y*stride+cols])
	}
	var state [4 * 64]float64
	sH0 := state[0:cols]
	sE1 := state[64 : 64+cols]
	sO1 := state[128 : 128+cols]
	sE2 := state[192 : 192+cols]
	lo0, lo1 := block[:cols], block[cols:2*cols]
	hi0 := data[lowCount*stride : lowCount*stride+cols]
	hi1 := data[(lowCount+1)*stride : (lowCount+1)*stride+cols]
	var mainPairs, dstOff, hiOff int
	if even == 0 {
		for i := range cols {
			l0, h0 := lo0[i]*liftScale, hi0[i]*invLiftScale
			l1, h1 := lo1[i]*liftScale, hi1[i]*invLiftScale
			e10 := l0 + float64((-liftDelta)*(h0+h0))
			e11 := l1 + float64((-liftDelta)*(h0+h1))
			o10 := h0 + float64((-liftGamma)*(e10+e11))
			e20 := e10 + float64((-liftBeta)*(o10+o10))
			sH0[i], sE1[i], sO1[i], sE2[i] = h1, e11, o10, e20
		}
		mainPairs = highCount - 2
		dstOff = 0
		hiOff = lowCount + 2
	} else {
		hi2 := data[(lowCount+2)*stride : (lowCount+2)*stride+cols]
		out0 := data[:cols]
		for i := range cols {
			h0, l0 := hi0[i]*invLiftScale, lo0[i]*liftScale
			h1, l1 := hi1[i]*invLiftScale, lo1[i]*liftScale
			h2 := hi2[i] * invLiftScale
			e10 := l0 + float64((-liftDelta)*(h0+h1))
			e11 := l1 + float64((-liftDelta)*(h1+h2))
			o10 := h0 + float64((-liftGamma)*(e10+e10))
			o11 := h1 + float64((-liftGamma)*(e10+e11))
			e20 := e10 + float64((-liftBeta)*(o10+o11))
			out0[i] = o10 + float64((-liftAlpha)*(e20+e20))
			sH0[i], sE1[i], sO1[i], sE2[i] = h2, e11, o11, e20
		}
		mainPairs = min(lowCount-2, highCount-3)
		dstOff = 1
		hiOff = lowCount + 3
	}
	simdLift97ColInvChunkF64(data, stride, block, &state, dstOff, hiOff, cols, mainPairs)
	if h&1 == even {
		d0 := data[(h-4)*stride : (h-4)*stride+cols]
		d1 := data[(h-3)*stride : (h-3)*stride+cols]
		d2 := data[(h-2)*stride : (h-2)*stride+cols]
		d3 := data[(h-1)*stride : (h-1)*stride+cols]
		for i := range cols {
			pH0, pE1, pO1, pE2 := sH0[i], sE1[i], sO1[i], sE2[i]
			o1Last := pH0 + float64((-liftGamma)*(pE1+pE1))
			e2Last := pE1 + float64((-liftBeta)*(pO1+o1Last))
			o2Prev := pO1 + float64((-liftAlpha)*(pE2+e2Last))
			o2Last := o1Last + float64((-liftAlpha)*(e2Last+e2Last))
			d0[i], d1[i], d2[i], d3[i] = pE2, o2Prev, e2Last, o2Last
		}
		return
	}
	loLast := block[(lowCount-1)*cols : lowCount*cols]
	d0 := data[(h-5)*stride : (h-5)*stride+cols]
	d1 := data[(h-4)*stride : (h-4)*stride+cols]
	d2 := data[(h-3)*stride : (h-3)*stride+cols]
	d3 := data[(h-2)*stride : (h-2)*stride+cols]
	d4 := data[(h-1)*stride : (h-1)*stride+cols]
	for i := range cols {
		pH0, pE1, pO1, pE2 := sH0[i], sE1[i], sO1[i], sE2[i]
		l0Last := loLast[i] * liftScale
		e1Last := l0Last + float64((-liftDelta)*(pH0+pH0))
		o1Last := pH0 + float64((-liftGamma)*(pE1+e1Last))
		e2Prev := pE1 + float64((-liftBeta)*(pO1+o1Last))
		o2Prev := pO1 + float64((-liftAlpha)*(pE2+e2Prev))
		e2Last := e1Last + float64((-liftBeta)*(o1Last+o1Last))
		o2Last := o1Last + float64((-liftAlpha)*(e2Prev+e2Last))
		d0[i], d1[i], d2[i], d3[i], d4[i] = pE2, o2Prev, e2Prev, o2Last, e2Last
	}
}

// liftCols97StripForwardF64 对单列条带执行单趟L1环缓冲9/7 float64垂直正提升，低频直写主平面、高频半缓冲回拷
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 工作缓冲, cols 当前条带列数, h 行数, originY 纵轴起点
func liftCols97StripForwardF64(data []float64, stride int, block []float64, cols, h, originY int) {
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	highCount := h - lowCount
	if h < 12 || cols > 64 {
		liftCols97PairOutF64(block, cols, data, stride, cols, h, odd, liftAlpha, liftBeta)
		liftCols97PairF64(block, cols, cols, h, odd, liftGamma, liftDelta)
		for y := range lowCount {
			simdScaleCopyRowF64(data[y*stride:y*stride+cols], block[(2*y+even)*cols:(2*y+even+1)*cols], invLiftScale)
		}
		for y := lowCount; y < h; y++ {
			simdScaleCopyRowF64(data[y*stride:y*stride+cols], block[(2*(y-lowCount)+odd)*cols:(2*(y-lowCount)+odd+1)*cols], liftScale)
		}
		return
	}
	var state [4 * 64]float64
	sE0 := state[0:cols]
	sO1 := state[64 : 64+cols]
	sE1 := state[128 : 128+cols]
	sO2 := state[192 : 192+cols]
	var mainPairs, srcOff, dstLoOff, dstHiOff int
	if even == 0 {
		r0 := data[:cols]
		r1 := data[stride : stride+cols]
		r2 := data[2*stride : 2*stride+cols]
		r3 := data[3*stride : 3*stride+cols]
		r4 := data[4*stride : 4*stride+cols]
		for i := range cols {
			e0, o0, e1, o1, e2 := r0[i], r1[i], r2[i], r3[i], r4[i]
			o10 := o0 + float64(liftAlpha*(e0+e1))
			o11 := o1 + float64(liftAlpha*(e1+e2))
			e10 := e0 + float64(liftBeta*(o10+o10))
			e11 := e1 + float64(liftBeta*(o10+o11))
			o20 := o10 + float64(liftGamma*(e10+e11))
			e20 := e10 + float64(liftDelta*(o20+o20))
			r0[i] = e20 * invLiftScale
			sE0[i], sO1[i], sE1[i], sO2[i] = e2, o11, e11, o20
		}
		mainPairs = lowCount - 3
		srcOff = 5
		dstLoOff = 1
		dstHiOff = 0
	} else {
		r0 := data[:cols]
		r1 := data[stride : stride+cols]
		r2 := data[2*stride : 2*stride+cols]
		r3 := data[3*stride : 3*stride+cols]
		for i := range cols {
			o0, e0, o1, e1 := r0[i], r1[i], r2[i], r3[i]
			o10 := o0 + float64(liftAlpha*(e0+e0))
			o11 := o1 + float64(liftAlpha*(e0+e1))
			e10 := e0 + float64(liftBeta*(o10+o11))
			o20 := o10 + float64(liftGamma*(e10+e10))
			sE0[i], sO1[i], sE1[i], sO2[i] = e1, o11, e10, o20
		}
		mainPairs = lowCount - 2
		srcOff = 4
		dstLoOff = 0
		dstHiOff = 0
	}
	simdLift97ColFwdChunkF64(data, stride, block, &state, srcOff, dstLoOff, dstHiOff, cols, mainPairs)
	loA := data[(lowCount-2)*stride : (lowCount-2)*stride+cols]
	loB := data[(lowCount-1)*stride : (lowCount-1)*stride+cols]
	if (even == 0 && lowCount == highCount) || (even == 1 && highCount > lowCount) {
		rLast := data[(h-1)*stride : (h-1)*stride+cols]
		hiA := block[(highCount-3)*cols : (highCount-2)*cols]
		hiB := block[(highCount-2)*cols : (highCount-1)*cols]
		hiC := block[(highCount-1)*cols : highCount*cols]
		for i := range cols {
			pE0, pO1, pE1, pO2 := sE0[i], sO1[i], sE1[i], sO2[i]
			o1Last := rLast[i] + float64(liftAlpha*(pE0+pE0))
			e1Last := pE0 + float64(liftBeta*(pO1+o1Last))
			o2Prev := pO1 + float64(liftGamma*(pE1+e1Last))
			e2Prev := pE1 + float64(liftDelta*(pO2+o2Prev))
			o2Last := o1Last + float64(liftGamma*(e1Last+e1Last))
			e2Last := e1Last + float64(liftDelta*(o2Prev+o2Last))
			loA[i] = e2Prev * invLiftScale
			loB[i] = e2Last * invLiftScale
			hiA[i] = pO2 * liftScale
			hiB[i] = o2Prev * liftScale
			hiC[i] = o2Last * liftScale
		}
	} else {
		hiA := block[(highCount-2)*cols : (highCount-1)*cols]
		hiB := block[(highCount-1)*cols : highCount*cols]
		for i := range cols {
			pE0, pO1, pE1, pO2 := sE0[i], sO1[i], sE1[i], sO2[i]
			e1Last := pE0 + float64(liftBeta*(pO1+pO1))
			o2Last := pO1 + float64(liftGamma*(pE1+e1Last))
			e2Prev := pE1 + float64(liftDelta*(pO2+o2Last))
			e2Last := e1Last + float64(liftDelta*(o2Last+o2Last))
			loA[i] = e2Prev * invLiftScale
			loB[i] = e2Last * invLiftScale
			hiA[i] = pO2 * liftScale
			hiB[i] = o2Last * liftScale
		}
	}
	for y := range highCount {
		copy(data[(lowCount+y)*stride:(lowCount+y)*stride+cols], block[y*cols:(y+1)*cols])
	}
}

// liftCols97StripInverseF32 对单列条带执行单趟L1环缓冲9/7 float32垂直逆提升，仅备份低频半缓冲并融合直写主平面
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 工作缓冲, cols 当前条带列数, h 行数, originY 纵轴起点
func liftCols97StripInverseF32(data []float32, stride int, block []float32, cols, h, originY int) {
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	highCount := h - lowCount
	if h < 12 || cols > 64 {
		for y := range lowCount {
			dstY := 2*y + even
			simdScaleCopyRowF32(block[dstY*cols:(dstY+1)*cols], data[y*stride:y*stride+cols], liftScale32)
		}
		for y := lowCount; y < h; y++ {
			dstY := 2*(y-lowCount) + odd
			simdScaleCopyRowF32(block[dstY*cols:(dstY+1)*cols], data[y*stride:y*stride+cols], invLiftScale32)
		}
		liftCols97PairF32(block, cols, cols, h, even, -liftDelta32, -liftGamma32)
		liftCols97PairOutF32(data, stride, block, cols, cols, h, even, -liftBeta32, -liftAlpha32)
		return
	}
	for y := range lowCount {
		copy(block[y*cols:(y+1)*cols], data[y*stride:y*stride+cols])
	}
	var state [4 * 64]float32
	sH0 := state[0:cols]
	sE1 := state[64 : 64+cols]
	sO1 := state[128 : 128+cols]
	sE2 := state[192 : 192+cols]
	lo0, lo1 := block[:cols], block[cols:2*cols]
	hi0 := data[lowCount*stride : lowCount*stride+cols]
	hi1 := data[(lowCount+1)*stride : (lowCount+1)*stride+cols]
	var mainPairs, dstOff, hiOff int
	if even == 0 {
		for i := range cols {
			l0, h0 := lo0[i]*liftScale32, hi0[i]*invLiftScale32
			l1, h1 := lo1[i]*liftScale32, hi1[i]*invLiftScale32
			e10 := l0 + float32((-liftDelta32)*(h0+h0))
			e11 := l1 + float32((-liftDelta32)*(h0+h1))
			o10 := h0 + float32((-liftGamma32)*(e10+e11))
			e20 := e10 + float32((-liftBeta32)*(o10+o10))
			sH0[i], sE1[i], sO1[i], sE2[i] = h1, e11, o10, e20
		}
		mainPairs = highCount - 2
		dstOff = 0
		hiOff = lowCount + 2
	} else {
		hi2 := data[(lowCount+2)*stride : (lowCount+2)*stride+cols]
		out0 := data[:cols]
		for i := range cols {
			h0, l0 := hi0[i]*invLiftScale32, lo0[i]*liftScale32
			h1, l1 := hi1[i]*invLiftScale32, lo1[i]*liftScale32
			h2 := hi2[i] * invLiftScale32
			e10 := l0 + float32((-liftDelta32)*(h0+h1))
			e11 := l1 + float32((-liftDelta32)*(h1+h2))
			o10 := h0 + float32((-liftGamma32)*(e10+e10))
			o11 := h1 + float32((-liftGamma32)*(e10+e11))
			e20 := e10 + float32((-liftBeta32)*(o10+o11))
			out0[i] = o10 + float32((-liftAlpha32)*(e20+e20))
			sH0[i], sE1[i], sO1[i], sE2[i] = h2, e11, o11, e20
		}
		mainPairs = min(lowCount-2, highCount-3)
		dstOff = 1
		hiOff = lowCount + 3
	}
	simdLift97ColInvChunkF32(data, stride, block, &state, dstOff, hiOff, cols, mainPairs)
	if h&1 == even {
		d0 := data[(h-4)*stride : (h-4)*stride+cols]
		d1 := data[(h-3)*stride : (h-3)*stride+cols]
		d2 := data[(h-2)*stride : (h-2)*stride+cols]
		d3 := data[(h-1)*stride : (h-1)*stride+cols]
		for i := range cols {
			pH0, pE1, pO1, pE2 := sH0[i], sE1[i], sO1[i], sE2[i]
			o1Last := pH0 + float32((-liftGamma32)*(pE1+pE1))
			e2Last := pE1 + float32((-liftBeta32)*(pO1+o1Last))
			o2Prev := pO1 + float32((-liftAlpha32)*(pE2+e2Last))
			o2Last := o1Last + float32((-liftAlpha32)*(e2Last+e2Last))
			d0[i], d1[i], d2[i], d3[i] = pE2, o2Prev, e2Last, o2Last
		}
		return
	}
	loLast := block[(lowCount-1)*cols : lowCount*cols]
	d0 := data[(h-5)*stride : (h-5)*stride+cols]
	d1 := data[(h-4)*stride : (h-4)*stride+cols]
	d2 := data[(h-3)*stride : (h-3)*stride+cols]
	d3 := data[(h-2)*stride : (h-2)*stride+cols]
	d4 := data[(h-1)*stride : (h-1)*stride+cols]
	for i := range cols {
		pH0, pE1, pO1, pE2 := sH0[i], sE1[i], sO1[i], sE2[i]
		l0Last := loLast[i] * liftScale32
		e1Last := l0Last + float32((-liftDelta32)*(pH0+pH0))
		o1Last := pH0 + float32((-liftGamma32)*(pE1+e1Last))
		e2Prev := pE1 + float32((-liftBeta32)*(pO1+o1Last))
		o2Prev := pO1 + float32((-liftAlpha32)*(pE2+e2Prev))
		e2Last := e1Last + float32((-liftBeta32)*(o1Last+o1Last))
		o2Last := o1Last + float32((-liftAlpha32)*(e2Prev+e2Last))
		d0[i], d1[i], d2[i], d3[i], d4[i] = pE2, o2Prev, e2Prev, o2Last, e2Last
	}
}

// liftCols97StripForwardF32 对单列条带执行单趟L1环缓冲9/7 float32垂直正提升，低频直写主平面、高频半缓冲回拷
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 工作缓冲, cols 当前条带列数, h 行数, originY 纵轴起点
func liftCols97StripForwardF32(data []float32, stride int, block []float32, cols, h, originY int) {
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	highCount := h - lowCount
	if h < 12 || cols > 64 {
		liftCols97PairOutF32(block, cols, data, stride, cols, h, odd, liftAlpha32, liftBeta32)
		liftCols97PairF32(block, cols, cols, h, odd, liftGamma32, liftDelta32)
		for y := range lowCount {
			simdScaleCopyRowF32(data[y*stride:y*stride+cols], block[(2*y+even)*cols:(2*y+even+1)*cols], invLiftScale32)
		}
		for y := lowCount; y < h; y++ {
			simdScaleCopyRowF32(data[y*stride:y*stride+cols], block[(2*(y-lowCount)+odd)*cols:(2*(y-lowCount)+odd+1)*cols], liftScale32)
		}
		return
	}
	var state [4 * 64]float32
	sE0 := state[0:cols]
	sO1 := state[64 : 64+cols]
	sE1 := state[128 : 128+cols]
	sO2 := state[192 : 192+cols]
	var mainPairs, srcOff, dstLoOff, dstHiOff int
	if even == 0 {
		r0 := data[:cols]
		r1 := data[stride : stride+cols]
		r2 := data[2*stride : 2*stride+cols]
		r3 := data[3*stride : 3*stride+cols]
		r4 := data[4*stride : 4*stride+cols]
		for i := range cols {
			e0, o0, e1, o1, e2 := r0[i], r1[i], r2[i], r3[i], r4[i]
			o10 := o0 + float32(liftAlpha32*(e0+e1))
			o11 := o1 + float32(liftAlpha32*(e1+e2))
			e10 := e0 + float32(liftBeta32*(o10+o10))
			e11 := e1 + float32(liftBeta32*(o10+o11))
			o20 := o10 + float32(liftGamma32*(e10+e11))
			e20 := e10 + float32(liftDelta32*(o20+o20))
			r0[i] = e20 * invLiftScale32
			sE0[i], sO1[i], sE1[i], sO2[i] = e2, o11, e11, o20
		}
		mainPairs = lowCount - 3
		srcOff = 5
		dstLoOff = 1
		dstHiOff = 0
	} else {
		r0 := data[:cols]
		r1 := data[stride : stride+cols]
		r2 := data[2*stride : 2*stride+cols]
		r3 := data[3*stride : 3*stride+cols]
		for i := range cols {
			o0, e0, o1, e1 := r0[i], r1[i], r2[i], r3[i]
			o10 := o0 + float32(liftAlpha32*(e0+e0))
			o11 := o1 + float32(liftAlpha32*(e0+e1))
			e10 := e0 + float32(liftBeta32*(o10+o11))
			o20 := o10 + float32(liftGamma32*(e10+e10))
			sE0[i], sO1[i], sE1[i], sO2[i] = e1, o11, e10, o20
		}
		mainPairs = lowCount - 2
		srcOff = 4
		dstLoOff = 0
		dstHiOff = 0
	}
	simdLift97ColFwdChunkF32(data, stride, block, &state, srcOff, dstLoOff, dstHiOff, cols, mainPairs)
	loA := data[(lowCount-2)*stride : (lowCount-2)*stride+cols]
	loB := data[(lowCount-1)*stride : (lowCount-1)*stride+cols]
	if (even == 0 && lowCount == highCount) || (even == 1 && highCount > lowCount) {
		rLast := data[(h-1)*stride : (h-1)*stride+cols]
		hiA := block[(highCount-3)*cols : (highCount-2)*cols]
		hiB := block[(highCount-2)*cols : (highCount-1)*cols]
		hiC := block[(highCount-1)*cols : highCount*cols]
		for i := range cols {
			pE0, pO1, pE1, pO2 := sE0[i], sO1[i], sE1[i], sO2[i]
			o1Last := rLast[i] + float32(liftAlpha32*(pE0+pE0))
			e1Last := pE0 + float32(liftBeta32*(pO1+o1Last))
			o2Prev := pO1 + float32(liftGamma32*(pE1+e1Last))
			e2Prev := pE1 + float32(liftDelta32*(pO2+o2Prev))
			o2Last := o1Last + float32(liftGamma32*(e1Last+e1Last))
			e2Last := e1Last + float32(liftDelta32*(o2Prev+o2Last))
			loA[i] = e2Prev * invLiftScale32
			loB[i] = e2Last * invLiftScale32
			hiA[i] = pO2 * liftScale32
			hiB[i] = o2Prev * liftScale32
			hiC[i] = o2Last * liftScale32
		}
	} else {
		hiA := block[(highCount-2)*cols : (highCount-1)*cols]
		hiB := block[(highCount-1)*cols : highCount*cols]
		for i := range cols {
			pE0, pO1, pE1, pO2 := sE0[i], sO1[i], sE1[i], sO2[i]
			e1Last := pE0 + float32(liftBeta32*(pO1+pO1))
			o2Last := pO1 + float32(liftGamma32*(pE1+e1Last))
			e2Prev := pE1 + float32(liftDelta32*(pO2+o2Last))
			e2Last := e1Last + float32(liftDelta32*(o2Last+o2Last))
			loA[i] = e2Prev * invLiftScale32
			loB[i] = e2Last * invLiftScale32
			hiA[i] = pO2 * liftScale32
			hiB[i] = o2Last * liftScale32
		}
	}
	for y := range highCount {
		copy(data[(lowCount+y)*stride:(lowCount+y)*stride+cols], block[y*cols:(y+1)*cols])
	}
}

// waveletCols97 采用单趟L1环缓冲融合提升执行float64 9/7垂直变换，消除全高条带往返与L2溢出
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, strip 行主序分块列数, workers 并发数
// 返回: error 错误信息
func waveletCols97(ctx context.Context, pool *waveletPool, data []float64, stride int, bounds image.Rectangle, inverse bool, workBuf []float64, perWorker, strip, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	originY := bounds.Min.Y
	if h == 1 {
		if originY&1 == 0 {
			return ctx.Err()
		}
		for x := range w {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if inverse {
				wavelet97Inverse(data[x:x+1], originY)
			} else {
				wavelet97Forward(data[x:x+1], originY)
			}
		}
		return ctx.Err()
	}
	blocks := (w + strip - 1) / strip
	if inverse {
		return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*h]
			for blk := start; blk < end; blk++ {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := blk * strip
				cols := min(strip, w-x0)
				liftCols97StripInverseF64(data[x0:], stride, block, cols, h, originY)
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+strip*h]
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * strip
			cols := min(strip, w-x0)
			liftCols97StripForwardF64(data[x0:], stride, block, cols, h, originY)
		}
		return wctx.Err()
	})
}

// waveletRows97F32 原位执行float32 9/7分解级的全部行逆变换，宽行走AVX2/NEON分离高低频SIMD
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, workers 并发数
// 返回: error 错误信息
func waveletRows97F32(ctx context.Context, pool *waveletPool, data []float32, stride int, bounds image.Rectangle, workBuf []float32, perWorker, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	if w == 1 && bounds.Min.X&1 == 0 {
		return ctx.Err()
	}
	active := min(workers, max(1, h/4))
	originX := bounds.Min.X
	even := originX & 1
	if w >= 16 {
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			scratch := workBuf[id*perWorker : id*perWorker+w]
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				waveletRow97InverseF32(data[y*stride:y*stride+w], scratch, originX)
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
		scratch := workBuf[id*perWorker : id*perWorker+w]
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			row := data[y*stride : y*stride+w]
			if w == 1 {
				wavelet97InverseF32(row, originX)
				continue
			}
			waveletUnpackScale97F32(scratch, row, originX)
			lift97PairIntoF32(scratch, scratch, even, -liftDelta32, -liftGamma32)
			lift97PairIntoF32(row, scratch, even, -liftBeta32, -liftAlpha32)
		}
		return wctx.Err()
	})
}

// waveletCols97F32 采用单向流缩放与末轮直写AVX2/NEON SIMD执行float32 9/7垂直逆变换，消除条带回拷与回读冲突
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, strip 行主序分块列数, workers 并发数
// 返回: error 错误信息
func waveletCols97F32(ctx context.Context, pool *waveletPool, data []float32, stride int, bounds image.Rectangle, workBuf []float32, perWorker, strip, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	originY := bounds.Min.Y
	if h == 1 {
		if originY&1 == 0 {
			return ctx.Err()
		}
		for x := range w {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			data[x] *= 0.5
		}
		return ctx.Err()
	}
	blocks := (w + strip - 1) / strip
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+strip*h]
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * strip
			cols := min(strip, w-x0)
			liftCols97StripInverseF32(data[x0:], stride, block, cols, h, originY)
		}
		return wctx.Err()
	})
}

// waveletRows97F32Forward 原位执行float32 9/7分解级的全部行正变换，宽行走AVX2/NEON单趟融合SIMD
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, workers 并发数
// 返回: error 错误信息
func waveletRows97F32Forward(ctx context.Context, pool *waveletPool, data []float32, stride int, bounds image.Rectangle, workBuf []float32, perWorker, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	if w == 1 && bounds.Min.X&1 == 0 {
		return ctx.Err()
	}
	active := min(workers, max(1, h/4))
	originX := bounds.Min.X
	odd := 1 - (originX & 1)
	if w >= 12 {
		return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			scratch := workBuf[id*perWorker : id*perWorker+w]
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				waveletRow97ForwardF32(data[y*stride:y*stride+w], scratch, originX)
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
		scratch := workBuf[id*perWorker : id*perWorker+w]
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			row := data[y*stride : y*stride+w]
			if w == 1 {
				wavelet97ForwardF32(row, originX)
				continue
			}
			lift97PairIntoF32(scratch, row, odd, liftAlpha32, liftBeta32)
			lift97PairIntoF32(scratch, scratch, odd, liftGamma32, liftDelta32)
			waveletRepackScale97F32(row, scratch, originX)
		}
		return wctx.Err()
	})
}

// waveletCols97F32Forward 采用单趟L1环缓冲融合提升执行float32 9/7垂直正变换，低频直写主平面、高频半缓冲回拷
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, strip 行主序分块列数, workers 并发数
// 返回: error 错误信息
func waveletCols97F32Forward(ctx context.Context, pool *waveletPool, data []float32, stride int, bounds image.Rectangle, workBuf []float32, perWorker, strip, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	originY := bounds.Min.Y
	if h == 1 {
		if originY&1 == 0 {
			return ctx.Err()
		}
		for x := range w {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			data[x] *= 2
		}
		return ctx.Err()
	}
	blocks := (w + strip - 1) / strip
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+strip*h]
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * strip
			cols := min(strip, w-x0)
			liftCols97StripForwardF32(data[x0:], stride, block, cols, h, originY)
		}
		return wctx.Err()
	})
}

// runStripeWorkers 将连续索引范围按条带安全切分给多个工作Goroutine并行执行
// 入参: ctx Context, workers 并发上限, count 条带总数, minPerWorker 单Goroutine最小条带数, fn 区间处理函数
// 返回: error 错误信息
func runStripeWorkers(ctx context.Context, workers, count, minPerWorker int, fn func(context.Context, int, int) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if count <= 0 {
		return nil
	}
	n := resolveWorkers(workers)
	if minPerWorker > 0 {
		n = min(n, count/minPerWorker)
	}
	if n <= 1 || count <= 1 {
		return fn(ctx, 0, count)
	}
	n = min(n, count)
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	run := func(start, end int) {
		if err := fn(child, start, end); err != nil {
			mu.Lock()
			if firstErr == nil {
				firstErr = err
				cancel()
			}
			mu.Unlock()
		}
	}
	base, rem := count/n, count%n
	first := base
	if rem > 0 {
		first++
	}
	pos := first
	wg.Add(n - 1)
	for id := 1; id < n; id++ {
		size := base
		if id < rem {
			size++
		}
		start, end := pos, pos+size
		pos = end
		go func(start, end int) {
			defer wg.Done()
			run(start, end)
		}(start, end)
	}
	run(0, first)
	wg.Wait()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return firstErr
}

// runStripeWorkersWithPool 优先复用持久化小波工作池按条带并行执行，无池时按需临时并行
// 入参: ctx Context, pool 持久化工作池，可为nil, workers 并发上限, count 条带总数, minPerWorker 单Goroutine最小条带数, pure 是否无业务错误纯计算, fn 区间处理函数
// 返回: error 错误信息
func runStripeWorkersWithPool(ctx context.Context, pool *waveletPool, workers, count, minPerWorker int, pure bool, fn func(context.Context, int, int) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if count <= 0 {
		return nil
	}
	n := resolveWorkers(workers)
	if minPerWorker > 0 {
		n = min(n, count/minPerWorker)
	}
	if n <= 1 || count <= 1 {
		return fn(ctx, 0, count)
	}
	if pool == nil {
		pool = acquireWaveletPool(n)
		defer releaseWaveletPool(pool)
	}
	if pool != nil {
		if pure {
			return pool.dispatchPure(ctx, n, count, func(wctx context.Context, _, start, end int) error {
				return fn(wctx, start, end)
			})
		}
		return pool.dispatch(ctx, n, count, func(wctx context.Context, _, start, end int) error {
			return fn(wctx, start, end)
		})
	}
	return runStripeWorkers(ctx, workers, count, minPerWorker, fn)
}

// applyColorTransformWithPool 复用持久化工作池执行前三分量的RCT或ICT色彩变换
// 入参: ctx Context, pool 持久化工作池，可为nil, samples 三分量瓦片样本, reversible 是否可逆变换, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func applyColorTransformWithPool(ctx context.Context, pool *waveletPool, samples [3]tileSamples, reversible, inverse bool, workers int) error {
	if reversible {
		if samples[0].int32s != nil {
			return transformRCT(ctx, pool, [3][]int32{samples[0].int32s, samples[1].int32s, samples[2].int32s}, inverse, workers)
		}
		return transformRCT(ctx, pool, [3][]int64{samples[0].integers, samples[1].integers, samples[2].integers}, inverse, workers)
	}
	if samples[0].float32s != nil {
		return transformICTF32(ctx, pool, [3][]float32{samples[0].float32s, samples[1].float32s, samples[2].float32s}, inverse, workers)
	}
	return transformICT(ctx, pool, [3][]float64{samples[0].floats, samples[1].floats, samples[2].floats}, inverse, workers)
}

// transformRCT 对前三个等尺寸分量执行T.800附录G的可逆变换，复用工作池按条带安全并行
// 入参: ctx Context, pool 持久化工作池，可为nil, planes 分量样本, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformRCT[T int32 | int64](ctx context.Context, pool *waveletPool, planes [3][]T, inverse bool, workers int) error {
	total := len(planes[0])
	if total != len(planes[1]) || total != len(planes[2]) {
		return FormatError("component transform dimensions")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if total == 0 {
		return nil
	}
	p0, p1, p2 := planes[0], planes[1], planes[2]
	if _, is32 := any(p0).([]int32); is32 {
		c0, c1, c2 := any(p0).([]int32), any(p1).([]int32), any(p2).([]int32)
		if inverse {
			return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
				for base := start; base < end; base += colorChunkSamples {
					if err := wctx.Err(); err != nil {
						return err
					}
					hi := min(base+colorChunkSamples, end)
					simdRCTInverseI32(c0[base:hi], c1[base:hi], c2[base:hi])
				}
				return nil
			})
		}
		return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
			for base := start; base < end; base += colorChunkSamples {
				if err := wctx.Err(); err != nil {
					return err
				}
				hi := min(base+colorChunkSamples, end)
				simdRCTForwardI32(c0[base:hi], c1[base:hi], c2[base:hi])
			}
			return nil
		})
	}
	y64, cb64, cr64 := any(p0).([]int64), any(p1).([]int64), any(p2).([]int64)
	if inverse {
		return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, false, func(wctx context.Context, start, end int) error {
			for base := start; base < end; base += colorChunkSamples {
				if err := wctx.Err(); err != nil {
					return err
				}
				hi := min(base+colorChunkSamples, end)
				if !simdRCTInverseI64(y64[base:hi], cb64[base:hi], cr64[base:hi]) {
					return FormatError("component transform arithmetic range")
				}
			}
			return nil
		})
	}
	return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, false, func(wctx context.Context, start, end int) error {
		for base := start; base < end; base += colorChunkSamples {
			if err := wctx.Err(); err != nil {
				return err
			}
			hi := min(base+colorChunkSamples, end)
			if !simdRCTForwardI64(y64[base:hi], cb64[base:hi], cr64[base:hi]) {
				return FormatError("component transform arithmetic range")
			}
		}
		return nil
	})
}

// transformICTF32 对前三个等尺寸float32分量执行SIMD不可逆正/逆变换，复用工作池按条带并行
// 入参: ctx Context, pool 持久化工作池，可为nil, planes 分量样本, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformICTF32(ctx context.Context, pool *waveletPool, planes [3][]float32, inverse bool, workers int) error {
	total := len(planes[0])
	if total != len(planes[1]) || total != len(planes[2]) {
		return FormatError("component transform dimensions")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if total == 0 {
		return nil
	}
	p0, p1, p2 := planes[0], planes[1], planes[2]
	if inverse {
		return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
			for base := start; base < end; base += colorChunkSamples {
				if err := wctx.Err(); err != nil {
					return err
				}
				hi := min(base+colorChunkSamples, end)
				simdICTInverseF32(p0[base:hi], p1[base:hi], p2[base:hi])
			}
			return nil
		})
	}
	return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
		for base := start; base < end; base += colorChunkSamples {
			if err := wctx.Err(); err != nil {
				return err
			}
			hi := min(base+colorChunkSamples, end)
			simdICTForwardF32(p0[base:hi], p1[base:hi], p2[base:hi])
		}
		return nil
	})
}

// transformICT 对前三个等尺寸分量执行T.800附录G的不可逆变换，复用工作池按条带安全并行
// 入参: ctx Context, pool 持久化工作池，可为nil, planes 分量样本, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformICT(ctx context.Context, pool *waveletPool, planes [3][]float64, inverse bool, workers int) error {
	total := len(planes[0])
	if total != len(planes[1]) || total != len(planes[2]) {
		return FormatError("component transform dimensions")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if total == 0 {
		return nil
	}
	p0, p1, p2 := planes[0], planes[1], planes[2]
	if inverse {
		return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
			for base := start; base < end; base += colorChunkSamples {
				if err := wctx.Err(); err != nil {
					return err
				}
				hi := min(base+colorChunkSamples, end)
				simdICTInverseF64(p0[base:hi], p1[base:hi], p2[base:hi])
			}
			return nil
		})
	}
	return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
		for base := start; base < end; base += colorChunkSamples {
			if err := wctx.Err(); err != nil {
				return err
			}
			hi := min(base+colorChunkSamples, end)
			simdICTForwardF64(p0[base:hi], p1[base:hi], p2[base:hi])
		}
		return nil
	})
}

// quantizationScale 按T.800表E.1及式E-3计算不可逆子带步长
// 入参: precision 分量精度, orientation 子带方向, step 量化参数
// 返回: float64 量化步长
func quantizationScale(precision uint8, orientation bandOrientation, step quantStep) float64 {
	gain := int(orientation&1) + int((orientation>>1)&1)
	return math.Ldexp(1+float64(step.mantissa)/2048, int(precision)+gain-step.exponent)
}

// runWorkerTask 在后台工作Goroutine中执行单个阶段任务并安全捕获panic
// 入参: id 工作槽编号, task 阶段任务
func (p *waveletPool) runWorkerTask(id int, task waveletPhaseTask) {
	finished := false
	defer func() {
		if !finished {
			value := recover()
			p.mu.Lock()
			if !p.panicked {
				p.panicked, p.panicValue = true, value
				if p.cancel != nil {
					p.cancel()
				}
			}
			p.mu.Unlock()
		}
		p.wg.Done()
	}()
	if err := task.fn(task.ctx, id, task.start, task.end); err != nil {
		p.mu.Lock()
		if p.firstErr == nil {
			p.firstErr = err
			if p.cancel != nil {
				p.cancel()
			}
		}
		p.mu.Unlock()
	}
	finished = true
}

// scratchFor 返回指定工作槽专属的持久化码块工作缓冲，按需扩展内部码块容量
// 入参: id 工作槽编号, blockSize 所需码块样本数
// 返回: *blockScratch 工作复用缓冲
func (p *waveletPool) scratchFor(id, blockSize int) *blockScratch {
	s := p.scratches[id]
	if s == nil {
		s = acquireBlockScratch(blockSize)
		p.scratches[id] = s
		return s
	}
	if blockSize > 0 && blockSize <= 4096 && (s.block == nil || cap(s.block.mag32) < 4096) {
		s.block = newScratchBlockBuffer(4096)
	}
	return s
}

// capacity 返回工作池支持的总并发数（含调用Goroutine）
// 返回: int 总并发数
func (p *waveletPool) capacity() int {
	if p == nil {
		return 1
	}
	return len(p.ch) + 1
}

// dispatch 在当前阶段分发区间给持久化工作Goroutine，出错或panic时取消其余分支并等待全部完成
// 入参: ctx Context, active 本阶段参与并发数, count 总任务数, fn 区间处理函数
// 返回: error 错误信息
func (p *waveletPool) dispatch(ctx context.Context, active, count int, fn func(context.Context, int, int, int) error) error {
	if active <= 1 || count <= 1 || p == nil {
		return fn(ctx, 0, 0, count)
	}
	n := min(active, count, len(p.ch)+1)
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	p.firstErr = nil
	p.panicked = false
	p.panicValue = nil
	p.cancel = cancel
	base, rem := count/n, count%n
	first := base
	if rem > 0 {
		first++
	}
	pos := first
	p.wg.Add(n - 1)
	for id := 1; id < n; id++ {
		size := base
		if id < rem {
			size++
		}
		start, end := pos, pos+size
		pos = end
		p.ch[id-1] <- waveletPhaseTask{ctx: child, fn: fn, start: start, end: end}
	}
	func() {
		finished := false
		defer func() {
			if !finished {
				value := recover()
				p.mu.Lock()
				if !p.panicked {
					p.panicked, p.panicValue = true, value
					cancel()
				}
				p.mu.Unlock()
			}
		}()
		if err := fn(child, 0, 0, first); err != nil {
			p.mu.Lock()
			if p.firstErr == nil {
				p.firstErr = err
				cancel()
			}
			p.mu.Unlock()
		}
		finished = true
	}()
	p.wg.Wait()
	p.cancel = nil
	if p.panicked {
		val := p.panicValue
		p.panicked = false
		p.panicValue = nil
		panic(val)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return p.firstErr
}

// runTasksLoop 执行动态负载均衡码块任务循环，由预绑定方法值驱动以消除每次调度分配
// 入参: wctx 上下文, id 工作槽索引
// 返回: error 错误信息
func (p *waveletPool) runTasksLoop(wctx context.Context, id, _, _ int) error {
	scratch := p.scratchFor(id, p.taskBlockSize)
	count := p.taskCount
	reuse := p.taskReuse
	run := p.taskRun
	for {
		idx := int(p.taskNext.Add(1) - 1)
		if idx >= count {
			return nil
		}
		if err := wctx.Err(); err != nil {
			p.taskNext.Add(int64(count))
			return err
		}
		if err := run(wctx, idx, scratch, reuse); err != nil {
			p.taskNext.Add(int64(count))
			return err
		}
	}
}

// dispatchTasks 零堆分配唤醒持久化工作Goroutine动态领取并执行码块任务
// 入参: ctx Context, active 参与并发数, count 任务总数, blockSize 复用码块容量, reuseBlock 是否复用码块缓冲, run 单任务处理函数
// 返回: error 错误信息
func (p *waveletPool) dispatchTasks(ctx context.Context, active, count, blockSize int, reuseBlock bool, run func(context.Context, int, *blockScratch, bool) error) error {
	p.taskNext.Store(0)
	p.taskCount = count
	p.taskBlockSize = blockSize
	p.taskReuse = reuseBlock
	p.taskRun = run
	defer func() {
		p.taskRun = nil
	}()
	return p.dispatchPure(ctx, active, active, p.taskLoopFn)
}

// dispatchPure 在无内部业务错误的纯计算阶段分发区间，避免每阶段分配派生Context
// 入参: ctx Context, active 本阶段参与并发数, count 总任务数, fn 区间处理函数
// 返回: error 错误信息
func (p *waveletPool) dispatchPure(ctx context.Context, active, count int, fn func(context.Context, int, int, int) error) error {
	if active <= 1 || count <= 1 || p == nil {
		return fn(ctx, 0, 0, count)
	}
	n := min(active, count, len(p.ch)+1)
	p.firstErr = nil
	p.panicked = false
	p.panicValue = nil
	p.cancel = nil
	base, rem := count/n, count%n
	first := base
	if rem > 0 {
		first++
	}
	pos := first
	p.wg.Add(n - 1)
	for id := 1; id < n; id++ {
		size := base
		if id < rem {
			size++
		}
		start, end := pos, pos+size
		pos = end
		p.ch[id-1] <- waveletPhaseTask{ctx: ctx, fn: fn, start: start, end: end}
	}
	func() {
		finished := false
		defer func() {
			if !finished {
				value := recover()
				p.mu.Lock()
				if !p.panicked {
					p.panicked, p.panicValue = true, value
				}
				p.mu.Unlock()
			}
		}()
		if err := fn(ctx, 0, 0, first); err != nil {
			p.mu.Lock()
			if p.firstErr == nil {
				p.firstErr = err
			}
			p.mu.Unlock()
		}
		finished = true
	}()
	p.wg.Wait()
	if p.panicked {
		val := p.panicValue
		p.panicked = false
		p.panicValue = nil
		panic(val)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return p.firstErr
}

// grow 原地扩展持久化工作池的并发槽位至目标上限，复用已有工作Goroutine
// 入参: workers 目标总并发数（含调用Goroutine）
func (p *waveletPool) grow(workers int) {
	if p == nil || workers <= len(p.ch)+1 {
		return
	}
	oldWorkers := len(p.ch) + 1
	need := workers - oldWorkers
	scratches := make([]*blockScratch, workers)
	copy(scratches, p.scratches)
	p.scratches = scratches
	for i := range need {
		ch := make(chan waveletPhaseTask, 1)
		p.ch = append(p.ch, ch)
		id := oldWorkers + i
		p.done.Add(1)
		go func() {
			defer p.done.Done()
			for task := range ch {
				p.runWorkerTask(id, task)
			}
		}()
	}
}

// trimScratches 回收工作槽内超大临时切片防止大内存常驻，保留常规4KB码块状态缓冲以便复用
func (p *waveletPool) trimScratches() {
	for _, s := range p.scratches {
		if s == nil {
			continue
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
			if cap(s.block.mag32) > t1MaxMagElems {
				s.block = nil
			} else if cap(s.block.magnitude) > 4096 {
				s.block.magnitude = nil
			}
		}
	}
}

// close 关闭全部持久化工作Goroutine并归还所有工作槽缓冲
func (p *waveletPool) close() {
	if p == nil {
		return
	}
	for _, ch := range p.ch {
		close(ch)
	}
	p.done.Wait()
	for i, s := range p.scratches {
		if s != nil {
			releaseBlockScratch(s)
			p.scratches[i] = nil
		}
	}
}
