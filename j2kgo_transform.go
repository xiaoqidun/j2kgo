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
	"sync"
)

// 分量变换并行阈值、块大小及IEEE-754非有限值指数掩码
const (
	colorParallelSamples = 65536
	colorChunkSamples    = 4096
	float64ExpMask       = 0x7ff0000000000000
)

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

// applyColorTransform 按样本类型和并发上限执行前三分量的RCT或ICT色彩变换
// 入参: ctx Context, samples 三分量瓦片样本, reversible 是否可逆变换, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func applyColorTransform(ctx context.Context, samples [3]tileSamples, reversible, inverse bool, workers int) error {
	if reversible {
		if samples[0].int32s != nil {
			return transformRCT(ctx, [3][]int32{samples[0].int32s, samples[1].int32s, samples[2].int32s}, inverse, workers)
		}
		return transformRCT(ctx, [3][]int64{samples[0].integers, samples[1].integers, samples[2].integers}, inverse, workers)
	}
	return transformICT(ctx, [3][]float64{samples[0].floats, samples[1].floats, samples[2].floats}, inverse, workers)
}

// transformRCT 对前三个等尺寸分量执行T.800附录G的可逆变换，按条带安全并行
// 入参: ctx Context, planes 分量样本, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformRCT[T int32 | int64](ctx context.Context, planes [3][]T, inverse bool, workers int) error {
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
			return runStripeWorkers(ctx, workers, total, colorParallelSamples/2, func(wctx context.Context, start, end int) error {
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
		return runStripeWorkers(ctx, workers, total, colorParallelSamples/2, func(wctx context.Context, start, end int) error {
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
		return runStripeWorkers(ctx, workers, total, colorParallelSamples/2, func(wctx context.Context, start, end int) error {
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
	return runStripeWorkers(ctx, workers, total, colorParallelSamples/2, func(wctx context.Context, start, end int) error {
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

// transformICT 对前三个等尺寸分量执行T.800附录G的不可逆变换，按条带安全并行
// 入参: ctx Context, planes 分量样本, inverse 是否逆变换, workers 并发上限
// 返回: error 错误信息
func transformICT(ctx context.Context, planes [3][]float64, inverse bool, workers int) error {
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
		return runStripeWorkers(ctx, workers, total, colorParallelSamples/2, func(wctx context.Context, start, end int) error {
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
	return runStripeWorkers(ctx, workers, total, colorParallelSamples/2, func(wctx context.Context, start, end int) error {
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
