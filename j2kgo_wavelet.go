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
	"sync"
)

// 不可逆9/7小波的提升系数及归一化系数
const (
	liftAlpha = -1.586134342059924
	liftBeta  = -0.052980118572961
	liftGamma = 0.882911075530934
	liftDelta = 0.443506852043971
	liftScale = 1.230174104914001
)

// 小波垂直列分块宽度及启用并行的最小样本数
const (
	waveletColStrip        = 8
	waveletParallelSamples = 16384
)

// waveletSample 小波变换样本类型
type waveletSample interface {
	int32 | int64 | float64
}

// waveletPhaseTask 描述持久化小波工作Goroutine单阶段执行的区间
type waveletPhaseTask struct {
	start int
	end   int
}

// waveletPool 复用单一持久化工作Goroutine组执行多级小波变换，避免每级重建调度开销
type waveletPool struct {
	ctx      context.Context
	cancel   context.CancelFunc
	ch       []chan waveletPhaseTask
	fn       func(context.Context, int, int, int) error
	wg       sync.WaitGroup
	done     sync.WaitGroup
	mu       sync.Mutex
	firstErr error
}

// newWaveletPool 启动固定数量的持久化小波工作Goroutine
// 入参: ctx Context, workers 总并发数（含调用Goroutine）
// 返回: *waveletPool 持久化工作池
func newWaveletPool(ctx context.Context, workers int) *waveletPool {
	child, cancel := context.WithCancel(ctx)
	p := &waveletPool{ctx: child, cancel: cancel, ch: make([]chan waveletPhaseTask, workers-1)}
	for i := range p.ch {
		ch := make(chan waveletPhaseTask, 1)
		p.ch[i] = ch
		id := i + 1
		p.done.Add(1)
		go func() {
			defer p.done.Done()
			for task := range ch {
				if err := p.fn(p.ctx, id, task.start, task.end); err != nil {
					p.mu.Lock()
					if p.firstErr == nil {
						p.firstErr = err
						p.cancel()
					}
					p.mu.Unlock()
				}
				p.wg.Done()
			}
		}()
	}
	return p
}

// dispatch 在当前阶段分发区间给持久化工作Goroutine并等待全部完成
// 入参: ctx Context, active 本阶段参与并发数, count 总任务数, fn 区间处理函数
// 返回: error 错误信息
func (p *waveletPool) dispatch(ctx context.Context, active, count int, fn func(context.Context, int, int, int) error) error {
	if active <= 1 || count <= 1 || p == nil {
		return fn(ctx, 0, 0, count)
	}
	n := min(active, count, len(p.ch)+1)
	p.fn = fn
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
		p.ch[id-1] <- waveletPhaseTask{start: start, end: end}
	}
	if err := fn(p.ctx, 0, 0, first); err != nil {
		p.mu.Lock()
		if p.firstErr == nil {
			p.firstErr = err
			p.cancel()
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
	p.cancel()
}

// wavelet53Inverse 执行单轴5/3提升逆变换，保留交错顺序
// 入参: values 样本, origin 轴起点
func wavelet53Inverse[T int32 | int64](values []T, origin int) {
	n := len(values)
	if n < 2 {
		if n == 1 && origin&1 != 0 {
			values[0] >>= 1
		}
		return
	}
	even := origin & 1
	update53Inverse(values, even)
	predict53Inverse(values, 1-even)
}

// wavelet53Forward 执行单轴5/3提升正变换，保留交错顺序
// 入参: values 样本, origin 轴起点
func wavelet53Forward[T int32 | int64](values []T, origin int) {
	n := len(values)
	if n < 2 {
		if n == 1 && origin&1 != 0 {
			values[0] <<= 1
		}
		return
	}
	even := origin & 1
	predict53Forward(values, 1-even)
	update53Forward(values, even)
}

// update53Inverse 执行5/3小波逆向更新步骤
// 入参: values 样本, parity 待处理下标的奇偶性
func update53Inverse[T int32 | int64](values []T, parity int) {
	last := len(values) - 1
	_ = values[last]
	if parity == 0 {
		values[0] -= (values[1] + values[1] + 2) >> 2
		for i := 2; i < last; i += 2 {
			values[i] -= (values[i-1] + values[i+1] + 2) >> 2
		}
		if last&1 == 0 {
			values[last] -= (values[last-1] + values[last-1] + 2) >> 2
		}
		return
	}
	for i := 1; i < last; i += 2 {
		values[i] -= (values[i-1] + values[i+1] + 2) >> 2
	}
	if last&1 == 1 {
		values[last] -= (values[last-1] + values[last-1] + 2) >> 2
	}
}

// update53Forward 执行5/3小波正向更新步骤
// 入参: values 样本, parity 待处理下标的奇偶性
func update53Forward[T int32 | int64](values []T, parity int) {
	last := len(values) - 1
	_ = values[last]
	if parity == 0 {
		values[0] += (values[1] + values[1] + 2) >> 2
		for i := 2; i < last; i += 2 {
			values[i] += (values[i-1] + values[i+1] + 2) >> 2
		}
		if last&1 == 0 {
			values[last] += (values[last-1] + values[last-1] + 2) >> 2
		}
		return
	}
	for i := 1; i < last; i += 2 {
		values[i] += (values[i-1] + values[i+1] + 2) >> 2
	}
	if last&1 == 1 {
		values[last] += (values[last-1] + values[last-1] + 2) >> 2
	}
}

// predict53Inverse 执行5/3小波逆向预测步骤
// 入参: values 样本, parity 待处理下标的奇偶性
func predict53Inverse[T int32 | int64](values []T, parity int) {
	last := len(values) - 1
	_ = values[last]
	if parity == 0 {
		values[0] += (values[1] + values[1]) >> 1
		for i := 2; i < last; i += 2 {
			values[i] += (values[i-1] + values[i+1]) >> 1
		}
		if last&1 == 0 {
			values[last] += (values[last-1] + values[last-1]) >> 1
		}
		return
	}
	for i := 1; i < last; i += 2 {
		values[i] += (values[i-1] + values[i+1]) >> 1
	}
	if last&1 == 1 {
		values[last] += (values[last-1] + values[last-1]) >> 1
	}
}

// predict53Forward 执行5/3小波正向预测步骤
// 入参: values 样本, parity 待处理下标的奇偶性
func predict53Forward[T int32 | int64](values []T, parity int) {
	last := len(values) - 1
	_ = values[last]
	if parity == 0 {
		values[0] -= (values[1] + values[1]) >> 1
		for i := 2; i < last; i += 2 {
			values[i] -= (values[i-1] + values[i+1]) >> 1
		}
		if last&1 == 0 {
			values[last] -= (values[last-1] + values[last-1]) >> 1
		}
		return
	}
	for i := 1; i < last; i += 2 {
		values[i] -= (values[i-1] + values[i+1]) >> 1
	}
	if last&1 == 1 {
		values[last] -= (values[last-1] + values[last-1]) >> 1
	}
}

// wavelet97Inverse 执行单轴9/7提升逆变换，保留交错顺序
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
	odd := 1 - even
	for i := even; i < n; i += 2 {
		values[i] *= liftScale
	}
	for i := odd; i < n; i += 2 {
		values[i] /= liftScale
	}
	lift97(values, even, -liftDelta)
	lift97(values, odd, -liftGamma)
	lift97(values, even, -liftBeta)
	lift97(values, odd, -liftAlpha)
}

// wavelet97Forward 执行单轴9/7提升正变换，保留交错顺序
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
	lift97(values, odd, liftAlpha)
	lift97(values, even, liftBeta)
	lift97(values, odd, liftGamma)
	lift97(values, even, liftDelta)
	for i := even; i < n; i += 2 {
		values[i] /= liftScale
	}
	for i := odd; i < n; i += 2 {
		values[i] *= liftScale
	}
}

// lift97 执行一轮浮点提升
// 入参: values 样本, parity 待处理下标的奇偶性, factor 提升系数
func lift97(values []float64, parity int, factor float64) {
	last := len(values) - 1
	_ = values[last]
	if parity == 0 {
		values[0] += factor * (values[1] + values[1])
		for i := 2; i < last; i += 2 {
			values[i] += factor * (values[i-1] + values[i+1])
		}
		if last&1 == 0 {
			values[last] += factor * (values[last-1] + values[last-1])
		}
		return
	}
	for i := 1; i < last; i += 2 {
		values[i] += factor * (values[i-1] + values[i+1])
	}
	if last&1 == 1 {
		values[last] += factor * (values[last-1] + values[last-1])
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

// transformWavelet53 使用静态特化5/3提升路径与单一持久化工作池执行二维多级变换
// 入参: ctx Context, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, budget 可用工作内存字节数, workers 并发上限
// 返回: error 错误信息
func transformWavelet53[T int32 | int64](ctx context.Context, data []T, stride int, bounds image.Rectangle, levels int, inverse bool, budget uint64, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, sampleElemBytes[T](), budget, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireWaveletWork[T](nWorkers * perWorker)
	defer releaseWaveletWork(workBuf)
	var pool *waveletPool
	if nWorkers > 1 {
		pool = newWaveletPool(ctx, nWorkers)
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

// transformWavelet97 使用静态特化9/7提升路径与单一持久化工作池执行二维多级变换
// 入参: ctx Context, data 样本, stride 行跨度, bounds 分量边界, levels 分解级数, inverse 是否逆变换, budget 可用工作内存字节数, workers 并发上限
// 返回: error 错误信息
func transformWavelet97(ctx context.Context, data []float64, stride int, bounds image.Rectangle, levels int, inverse bool, budget uint64, workers int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nWorkers, strip, perWorker, stages, err := planWavelet(len(data), stride, bounds, levels, 8, budget, workers)
	if err != nil || nWorkers == 0 {
		return err
	}
	workBuf := acquireWaveletWork[float64](nWorkers * perWorker)
	defer releaseWaveletWork(workBuf)
	var pool *waveletPool
	if nWorkers > 1 {
		pool = newWaveletPool(ctx, nWorkers)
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
		return pool.dispatch(ctx, active, h, func(wctx context.Context, id, start, end int) error {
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
				wavelet53Inverse(scratch, originX)
				copy(row, scratch)
			}
			return wctx.Err()
		})
	}
	return pool.dispatch(ctx, active, h, func(wctx context.Context, id, start, end int) error {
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
			wavelet53Forward(row, originX)
			waveletRepack(scratch, row, originX)
			copy(row, scratch)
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
		return pool.dispatch(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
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
	return pool.dispatch(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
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

// waveletRows97 原位执行9/7分解级的全部行变换
// 入参: ctx Context, pool 持久化工作池, data 样本, stride 行跨度, bounds 当前级边界, inverse 是否逆变换, workBuf 工作缓冲, perWorker 单Goroutine缓冲长度, workers 并发数
// 返回: error 错误信息
func waveletRows97(ctx context.Context, pool *waveletPool, data []float64, stride int, bounds image.Rectangle, inverse bool, workBuf []float64, perWorker, workers int) error {
	w, h := bounds.Dx(), bounds.Dy()
	if w == 1 && bounds.Min.X&1 == 0 {
		return ctx.Err()
	}
	active := min(workers, max(1, h/4))
	originX := bounds.Min.X
	if inverse {
		return pool.dispatch(ctx, active, h, func(wctx context.Context, id, start, end int) error {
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
				waveletUnpack(scratch, row, originX)
				wavelet97Inverse(scratch, originX)
				copy(row, scratch)
			}
			return wctx.Err()
		})
	}
	return pool.dispatch(ctx, active, h, func(wctx context.Context, id, start, end int) error {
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
			wavelet97Forward(row, originX)
			waveletRepack(scratch, row, originX)
			copy(row, scratch)
		}
		return wctx.Err()
	})
}

// waveletCols97 按奇数对齐列步长分块转置执行9/7垂直变换，消除L1D组相联冲突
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
		return pool.dispatch(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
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
						wavelet97Inverse(block[c*cs:c*cs+h], originY)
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
					wavelet97Inverse(block[c*cs:c*cs+h], originY)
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
	return pool.dispatch(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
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
					wavelet97Forward(block[c*cs:c*cs+h], originY)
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
				wavelet97Forward(block[c*cs:c*cs+h], originY)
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
