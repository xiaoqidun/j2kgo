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
	"math"
	"sync"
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

// 小波垂直列分块宽度及启用并行的最小样本数
const (
	waveletColStrip        = 8
	waveletParallelSamples = 16384
)

// 分量变换并行阈值、块大小及IEEE-754非有限值指数掩码
const (
	colorParallelSamples = 65536
	colorChunkSamples    = 4096
	float64ExpMask       = 0x7ff0000000000000
)

// waveletSample 小波变换样本类型
type waveletSample interface {
	int32 | int64 | float64
}

// waveletPhaseTask 描述持久化小波工作Goroutine单阶段执行的上下文与区间
type waveletPhaseTask struct {
	ctx   context.Context
	fn    func(context.Context, int, int, int) error
	start int
	end   int
}

// waveletPool 复用单一持久化工作Goroutine组跨瓦片与分量执行多级小波变换
type waveletPool struct {
	ch       []chan waveletPhaseTask
	wg       sync.WaitGroup
	done     sync.WaitGroup
	mu       sync.Mutex
	cancel   context.CancelFunc
	firstErr error
}

// newWaveletPool 启动固定数量的持久化小波工作Goroutine，并发不足2时返回nil
// 入参: workers 总并发数（含调用Goroutine）
// 返回: *waveletPool 持久化工作池
func newWaveletPool(workers int) *waveletPool {
	if workers <= 1 {
		return nil
	}
	p := &waveletPool{ch: make([]chan waveletPhaseTask, workers-1)}
	for i := range p.ch {
		ch := make(chan waveletPhaseTask, 1)
		p.ch[i] = ch
		id := i + 1
		p.done.Add(1)
		go func() {
			defer p.done.Done()
			for task := range ch {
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
				p.wg.Done()
			}
		}()
	}
	return p
}

// capacity 返回工作池支持的总并发数（含调用Goroutine）
// 返回: int 总并发数
func (p *waveletPool) capacity() int {
	if p == nil {
		return 1
	}
	return len(p.ch) + 1
}

// dispatch 在当前阶段分发区间给持久化工作Goroutine，出错时取消其余分支并等待全部完成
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
	if err := fn(child, 0, 0, first); err != nil {
		p.mu.Lock()
		if p.firstErr == nil {
			p.firstErr = err
			cancel()
		}
		p.mu.Unlock()
	}
	p.wg.Wait()
	p.cancel = nil
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return p.firstErr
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
	if err := fn(ctx, 0, 0, first); err != nil {
		p.mu.Lock()
		if p.firstErr == nil {
			p.firstErr = err
		}
		p.mu.Unlock()
	}
	p.wg.Wait()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return p.firstErr
}

// close 关闭全部持久化工作Goroutine并等待其退出
func (p *waveletPool) close() {
	if p == nil {
		return
	}
	for _, ch := range p.ch {
		close(ch)
	}
	p.done.Wait()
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

// planWavelet 校验几何参数与内存预算，计算工作并发数、列分块宽度和各分解级边界
// 入参: dataLen 样本切片长度, stride 行跨度, bounds 分量边界, levels 分解级数, elemBytes 单元素字节数, budget 可用工作内存字节数, workers 并发上限
// 返回: int 并发数, int 列分块宽度, int 单Goroutine缓冲元素数, [33]image.Rectangle 各级边界, error 错误信息
func planWavelet(dataLen, stride int, bounds image.Rectangle, levels int, elemBytes, budget uint64, workers int) (int, int, int, [33]image.Rectangle, error) {
	var stages [33]image.Rectangle
	w, h := bounds.Dx(), bounds.Dy()
	if levels < 0 || levels > 32 || w < 0 || h < 0 || stride < w || bounds.Min.X < 0 || bounds.Min.Y < 0 {
		return 0, 0, 0, stages, FormatError("wavelet geometry")
	}
	if w == 0 || h == 0 || levels == 0 {
		return 0, 0, 0, stages, nil
	}
	span, err := checkedProduct("wavelet samples", uint64(h-1), uint64(stride), uint64(dataLen))
	if err != nil {
		return 0, 0, 0, stages, err
	}
	if span+uint64(w) > uint64(dataLen) {
		return 0, 0, 0, stages, FormatError("wavelet buffer size")
	}
	if budget/(2*elemBytes) < uint64(max(w, h)) {
		return 0, 0, 0, stages, FormatError("wavelet buffer size")
	}
	nWorkers := 1
	if workers > 1 && uint64(w)*uint64(h) >= waveletParallelSamples {
		nWorkers = workers
	}
	strip := min(waveletColStrip, w)
	colStride := h
	if strip > 1 {
		colStride = h | 1
	}
	perWorker := max(w, strip*colStride)
	if nWorkers > 1 && uint64(nWorkers)*uint64(perWorker)*elemBytes > budget {
		nWorkers = max(1, int(budget/(uint64(perWorker)*elemBytes)))
	}
	if nWorkers == 1 && uint64(perWorker)*elemBytes > budget {
		strip = max(1, int((budget/elemBytes)/uint64(h|1)))
		if strip == 1 {
			colStride = h
		}
		perWorker = max(w, strip*colStride)
	}
	stages[0] = bounds
	for i := 1; i <= levels; i++ {
		prev := stages[i-1]
		stages[i] = image.Rect(ceilDiv(prev.Min.X, 2), ceilDiv(prev.Min.Y, 2), ceilDiv(prev.Max.X, 2), ceilDiv(prev.Max.Y, 2))
	}
	return nWorkers, strip, perWorker, stages, nil
}

// transformWavelet53WithPool 使用可复用工作池与静态特化5/3提升路径执行二维多级变换
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, budget 可用工作内存字节数, workers 并发上限
// 返回: error 错误信息
func transformWavelet53WithPool[T int32 | int64](ctx context.Context, pool *waveletPool, data []T, stride int, bounds image.Rectangle, levels int, inverse bool, budget uint64, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, sampleElemBytes[T](), budget, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireWaveletWork[T](nWorkers * perWorker)
	defer releaseWaveletWork(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = newWaveletPool(nWorkers)
		defer pool.close()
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

// transformWavelet97 使用静态特化9/7提升路径执行二维多级变换
// 入参: ctx Context, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, budget 可用工作内存字节数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97(ctx context.Context, data []float64, stride int, bounds image.Rectangle, levels int, inverse bool, budget uint64, workers int) error {
	return transformWavelet97WithPool(ctx, nil, data, stride, bounds, levels, inverse, budget, workers)
}

// transformWavelet97WithPool 使用可复用工作池与融合9/7提升路径执行二维多级变换
// 入参: ctx Context, pool 外部持久化工作池，nil时按需局部创建, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, budget 可用工作内存字节数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97WithPool(ctx context.Context, pool *waveletPool, data []float64, stride int, bounds image.Rectangle, levels int, inverse bool, budget uint64, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, 8, budget, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireFloat64Slice(nWorkers*perWorker, false)
	defer releaseFloat64Slice(workBuf)
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = newWaveletPool(nWorkers)
		defer pool.close()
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

// waveletRows53 原位执行5/3分解级的全部行变换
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

// waveletCols53 按奇数对齐列步长分块转置执行5/3垂直变换，消除L1D组相联冲突
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, strip 分块列数, workers 并发数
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
	colStride := h
	if strip > 1 {
		colStride = h | 1
	}
	blocks := (w + strip - 1) / strip
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	if inverse {
		return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*colStride]
			cs := colStride
			for blk := start; blk < end; blk++ {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := blk * strip
				cols := min(strip, w-x0)
				if cols == 8 {
					c1, c2, c3, c4, c5, c6, c7 := cs, 2*cs, 3*cs, 4*cs, 5*cs, 6*cs, 7*cs
					_ = block[c7+h-1]
					for y := range lowCount {
						dstY := 2*y + even
						row := data[y*stride+x0 : y*stride+x0+8]
						_ = row[7]
						block[dstY], block[c1+dstY], block[c2+dstY], block[c3+dstY] = row[0], row[1], row[2], row[3]
						block[c4+dstY], block[c5+dstY], block[c6+dstY], block[c7+dstY] = row[4], row[5], row[6], row[7]
					}
					for y := lowCount; y < h; y++ {
						dstY := 2*(y-lowCount) + odd
						row := data[y*stride+x0 : y*stride+x0+8]
						_ = row[7]
						block[dstY], block[c1+dstY], block[c2+dstY], block[c3+dstY] = row[0], row[1], row[2], row[3]
						block[c4+dstY], block[c5+dstY], block[c6+dstY], block[c7+dstY] = row[4], row[5], row[6], row[7]
					}
					for c := range 8 {
						wavelet53Inverse(block[c*cs:c*cs+h], originY)
					}
					for y := range h {
						row := data[y*stride+x0 : y*stride+x0+8]
						_ = row[7]
						row[0], row[1], row[2], row[3] = block[y], block[c1+y], block[c2+y], block[c3+y]
						row[4], row[5], row[6], row[7] = block[c4+y], block[c5+y], block[c6+y], block[c7+y]
					}
					continue
				}
				for y := range lowCount {
					dstY := 2*y + even
					row := data[y*stride+x0 : y*stride+x0+cols]
					for c := range cols {
						block[c*cs+dstY] = row[c]
					}
				}
				for y := lowCount; y < h; y++ {
					dstY := 2*(y-lowCount) + odd
					row := data[y*stride+x0 : y*stride+x0+cols]
					for c := range cols {
						block[c*cs+dstY] = row[c]
					}
				}
				for c := range cols {
					wavelet53Inverse(block[c*cs:c*cs+h], originY)
				}
				for y := range h {
					row := data[y*stride+x0 : y*stride+x0+cols]
					for c := range cols {
						row[c] = block[c*cs+y]
					}
				}
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+strip*colStride]
		cs := colStride
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * strip
			cols := min(strip, w-x0)
			if cols == 8 {
				c1, c2, c3, c4, c5, c6, c7 := cs, 2*cs, 3*cs, 4*cs, 5*cs, 6*cs, 7*cs
				_ = block[c7+h-1]
				for y := range h {
					row := data[y*stride+x0 : y*stride+x0+8]
					_ = row[7]
					block[y], block[c1+y], block[c2+y], block[c3+y] = row[0], row[1], row[2], row[3]
					block[c4+y], block[c5+y], block[c6+y], block[c7+y] = row[4], row[5], row[6], row[7]
				}
				for c := range 8 {
					wavelet53Forward(block[c*cs:c*cs+h], originY)
				}
				for y := range lowCount {
					srcY := 2*y + even
					row := data[y*stride+x0 : y*stride+x0+8]
					_ = row[7]
					row[0], row[1], row[2], row[3] = block[srcY], block[c1+srcY], block[c2+srcY], block[c3+srcY]
					row[4], row[5], row[6], row[7] = block[c4+srcY], block[c5+srcY], block[c6+srcY], block[c7+srcY]
				}
				for y := lowCount; y < h; y++ {
					srcY := 2*(y-lowCount) + odd
					row := data[y*stride+x0 : y*stride+x0+8]
					_ = row[7]
					row[0], row[1], row[2], row[3] = block[srcY], block[c1+srcY], block[c2+srcY], block[c3+srcY]
					row[4], row[5], row[6], row[7] = block[c4+srcY], block[c5+srcY], block[c6+srcY], block[c7+srcY]
				}
				continue
			}
			for y := range h {
				row := data[y*stride+x0 : y*stride+x0+cols]
				for c := range cols {
					block[c*cs+y] = row[c]
				}
			}
			for c := range cols {
				wavelet53Forward(block[c*cs:c*cs+h], originY)
			}
			for y := range lowCount {
				srcY := 2*y + even
				row := data[y*stride+x0 : y*stride+x0+cols]
				for c := range cols {
					row[c] = block[c*cs+srcY]
				}
			}
			for y := lowCount; y < h; y++ {
				srcY := 2*(y-lowCount) + odd
				row := data[y*stride+x0 : y*stride+x0+cols]
				for c := range cols {
					row[c] = block[c*cs+srcY]
				}
			}
		}
		return wctx.Err()
	})
}

// waveletRows97 原位执行9/7分解级的全部行变换，融合解交错缩放与提升步骤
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

// waveletCols97 按奇数对齐列步长分块转置执行9/7垂直变换，将缩放融合进转置加载与写回
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, strip 分块列数, workers 并发数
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
	colStride := h
	if strip > 1 {
		colStride = h | 1
	}
	blocks := (w + strip - 1) / strip
	even := originY & 1
	odd := 1 - even
	lowCount := (h + 1 - even) / 2
	if inverse {
		return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
			block := workBuf[id*perWorker : id*perWorker+strip*colStride]
			cs := colStride
			for blk := start; blk < end; blk++ {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := blk * strip
				cols := min(strip, w-x0)
				if cols == 8 {
					c1, c2, c3, c4, c5, c6, c7 := cs, 2*cs, 3*cs, 4*cs, 5*cs, 6*cs, 7*cs
					_ = block[c7+h-1]
					for y := range lowCount {
						dstY := 2*y + even
						row := data[y*stride+x0 : y*stride+x0+8]
						_ = row[7]
						block[dstY], block[c1+dstY], block[c2+dstY], block[c3+dstY] = row[0]*liftScale, row[1]*liftScale, row[2]*liftScale, row[3]*liftScale
						block[c4+dstY], block[c5+dstY], block[c6+dstY], block[c7+dstY] = row[4]*liftScale, row[5]*liftScale, row[6]*liftScale, row[7]*liftScale
					}
					for y := lowCount; y < h; y++ {
						dstY := 2*(y-lowCount) + odd
						row := data[y*stride+x0 : y*stride+x0+8]
						_ = row[7]
						block[dstY], block[c1+dstY], block[c2+dstY], block[c3+dstY] = row[0]*invLiftScale, row[1]*invLiftScale, row[2]*invLiftScale, row[3]*invLiftScale
						block[c4+dstY], block[c5+dstY], block[c6+dstY], block[c7+dstY] = row[4]*invLiftScale, row[5]*invLiftScale, row[6]*invLiftScale, row[7]*invLiftScale
					}
					for c := range 8 {
						col := block[c*cs : c*cs+h]
						lift97PairInto(col, col, even, -liftDelta, -liftGamma)
						lift97PairInto(col, col, even, -liftBeta, -liftAlpha)
					}
					for y := range h {
						row := data[y*stride+x0 : y*stride+x0+8]
						_ = row[7]
						row[0], row[1], row[2], row[3] = block[y], block[c1+y], block[c2+y], block[c3+y]
						row[4], row[5], row[6], row[7] = block[c4+y], block[c5+y], block[c6+y], block[c7+y]
					}
					continue
				}
				for y := range lowCount {
					dstY := 2*y + even
					row := data[y*stride+x0 : y*stride+x0+cols]
					for c := range cols {
						block[c*cs+dstY] = row[c] * liftScale
					}
				}
				for y := lowCount; y < h; y++ {
					dstY := 2*(y-lowCount) + odd
					row := data[y*stride+x0 : y*stride+x0+cols]
					for c := range cols {
						block[c*cs+dstY] = row[c] * invLiftScale
					}
				}
				for c := range cols {
					col := block[c*cs : c*cs+h]
					lift97PairInto(col, col, even, -liftDelta, -liftGamma)
					lift97PairInto(col, col, even, -liftBeta, -liftAlpha)
				}
				for y := range h {
					row := data[y*stride+x0 : y*stride+x0+cols]
					for c := range cols {
						row[c] = block[c*cs+y]
					}
				}
			}
			return wctx.Err()
		})
	}
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+strip*colStride]
		cs := colStride
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * strip
			cols := min(strip, w-x0)
			if cols == 8 {
				c1, c2, c3, c4, c5, c6, c7 := cs, 2*cs, 3*cs, 4*cs, 5*cs, 6*cs, 7*cs
				_ = block[c7+h-1]
				for y := range h {
					row := data[y*stride+x0 : y*stride+x0+8]
					_ = row[7]
					block[y], block[c1+y], block[c2+y], block[c3+y] = row[0], row[1], row[2], row[3]
					block[c4+y], block[c5+y], block[c6+y], block[c7+y] = row[4], row[5], row[6], row[7]
				}
				for c := range 8 {
					col := block[c*cs : c*cs+h]
					lift97PairInto(col, col, odd, liftAlpha, liftBeta)
					lift97PairInto(col, col, odd, liftGamma, liftDelta)
				}
				for y := range lowCount {
					srcY := 2*y + even
					row := data[y*stride+x0 : y*stride+x0+8]
					_ = row[7]
					row[0], row[1], row[2], row[3] = block[srcY]*invLiftScale, block[c1+srcY]*invLiftScale, block[c2+srcY]*invLiftScale, block[c3+srcY]*invLiftScale
					row[4], row[5], row[6], row[7] = block[c4+srcY]*invLiftScale, block[c5+srcY]*invLiftScale, block[c6+srcY]*invLiftScale, block[c7+srcY]*invLiftScale
				}
				for y := lowCount; y < h; y++ {
					srcY := 2*(y-lowCount) + odd
					row := data[y*stride+x0 : y*stride+x0+8]
					_ = row[7]
					row[0], row[1], row[2], row[3] = block[srcY]*liftScale, block[c1+srcY]*liftScale, block[c2+srcY]*liftScale, block[c3+srcY]*liftScale
					row[4], row[5], row[6], row[7] = block[c4+srcY]*liftScale, block[c5+srcY]*liftScale, block[c6+srcY]*liftScale, block[c7+srcY]*liftScale
				}
				continue
			}
			for y := range h {
				row := data[y*stride+x0 : y*stride+x0+cols]
				for c := range cols {
					block[c*cs+y] = row[c]
				}
			}
			for c := range cols {
				col := block[c*cs : c*cs+h]
				lift97PairInto(col, col, odd, liftAlpha, liftBeta)
				lift97PairInto(col, col, odd, liftGamma, liftDelta)
			}
			for y := range lowCount {
				srcY := 2*y + even
				row := data[y*stride+x0 : y*stride+x0+cols]
				for c := range cols {
					row[c] = block[c*cs+srcY] * invLiftScale
				}
			}
			for y := lowCount; y < h; y++ {
				srcY := 2*(y-lowCount) + odd
				row := data[y*stride+x0 : y*stride+x0+cols]
				for c := range cols {
					row[c] = block[c*cs+srcY] * liftScale
				}
			}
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

// applyColorTransform 按样本类型和并发上限执行前三分量的RCT或ICT色彩变换
// 入参: ctx Context, samples 三分量瓦片样本, reversible 是否可逆变换, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func applyColorTransform(ctx context.Context, samples [3]tileSamples, reversible, inverse bool, workers int) error {
	return applyColorTransformWithPool(ctx, nil, samples, reversible, inverse, workers)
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
		if inverse {
			return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, true, func(wctx context.Context, start, end int) error {
				for base := start; base < end; base += colorChunkSamples {
					if err := wctx.Err(); err != nil {
						return err
					}
					hi := min(base+colorChunkSamples, end)
					s0, s1, s2 := p0[base:hi], p1[base:hi], p2[base:hi]
					n := len(s0)
					_ = s1[n-1]
					_ = s2[n-1]
					for i := range s0 {
						a, b, c := s0[i], s1[i], s2[i]
						g := a - ((b + c) >> 2)
						s0[i], s1[i], s2[i] = c+g, g, b+g
					}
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
				s0, s1, s2 := p0[base:hi], p1[base:hi], p2[base:hi]
				n := len(s0)
				_ = s1[n-1]
				_ = s2[n-1]
				for i := range s0 {
					a, b, c := s0[i], s1[i], s2[i]
					s0[i], s1[i], s2[i] = (a+2*b+c)>>2, c-b, a-b
				}
			}
			return nil
		})
	}
	if inverse {
		return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, false, func(wctx context.Context, start, end int) error {
			for base := start; base < end; base += colorChunkSamples {
				if err := wctx.Err(); err != nil {
					return err
				}
				hi := min(base+colorChunkSamples, end)
				s0, s1, s2 := p0[base:hi], p1[base:hi], p2[base:hi]
				n := len(s0)
				_ = s1[n-1]
				_ = s2[n-1]
				for i := range s0 {
					a, b, c := int64(s0[i]), int64(s1[i]), int64(s2[i])
					if a < -1<<60 || a > 1<<60 || b < -1<<60 || b > 1<<60 || c < -1<<60 || c > 1<<60 {
						return FormatError("component transform arithmetic range")
					}
					g := a - ((b + c) >> 2)
					s0[i], s1[i], s2[i] = T(c+g), T(g), T(b+g)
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
			s0, s1, s2 := p0[base:hi], p1[base:hi], p2[base:hi]
			n := len(s0)
			_ = s1[n-1]
			_ = s2[n-1]
			for i := range s0 {
				a, b, c := int64(s0[i]), int64(s1[i]), int64(s2[i])
				if a < -1<<60 || a > 1<<60 || b < -1<<60 || b > 1<<60 || c < -1<<60 || c > 1<<60 {
					return FormatError("component transform arithmetic range")
				}
				s0[i], s1[i], s2[i] = T((a+2*b+c)>>2), T(c-b), T(a-b)
			}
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
		return runStripeWorkersWithPool(ctx, pool, workers, total, colorParallelSamples/2, false, func(wctx context.Context, start, end int) error {
			for base := start; base < end; base += colorChunkSamples {
				if err := wctx.Err(); err != nil {
					return err
				}
				hi := min(base+colorChunkSamples, end)
				s0, s1, s2 := p0[base:hi], p1[base:hi], p2[base:hi]
				n := len(s0)
				_ = s1[n-1]
				_ = s2[n-1]
				for i := range s0 {
					a, b, c := s0[i], s1[i], s2[i]
					r := a + 1.402*c
					g := a - 0.34413*b - 0.71414*c
					bl := a + 1.772*b
					if math.Float64bits(r)&float64ExpMask == float64ExpMask || math.Float64bits(g)&float64ExpMask == float64ExpMask || math.Float64bits(bl)&float64ExpMask == float64ExpMask {
						return FormatError("component transform nonfinite sample")
					}
					s0[i], s1[i], s2[i] = r, g, bl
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
			s0, s1, s2 := p0[base:hi], p1[base:hi], p2[base:hi]
			n := len(s0)
			_ = s1[n-1]
			_ = s2[n-1]
			for i := range s0 {
				a, b, c := s0[i], s1[i], s2[i]
				y := 0.299*a + 0.587*b + 0.114*c
				cb := -0.16875*a - 0.33126*b + 0.5*c
				cr := 0.5*a - 0.41869*b - 0.08131*c
				if math.Float64bits(y)&float64ExpMask == float64ExpMask || math.Float64bits(cb)&float64ExpMask == float64ExpMask || math.Float64bits(cr)&float64ExpMask == float64ExpMask {
					return FormatError("component transform nonfinite sample")
				}
				s0[i], s1[i], s2[i] = y, cb, cr
			}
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

// coefficientFloat 按当前精度区间中点重建不可逆系数
// 入参: index 系数索引, scale 量化步长
// 返回: float64 重建系数
func (b *codeBlock) coefficientFloat(index int, scale float64) float64 {
	flag := b.flags[index]
	if flag&blockSignificant == 0 {
		return 0
	}
	var mag uint64
	if b.use32 {
		mag = uint64(b.mag32[index])
	} else {
		mag = b.magnitude[index]
	}
	if mag == 0 {
		return 0
	}
	value := (float64(mag) + math.Ldexp(0.5, int(b.lowest[index]))) * scale
	if flag&blockNegative != 0 {
		return -value
	}
	return value
}
