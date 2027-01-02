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
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"math/bits"
)

// windowBlockTask 保存区域窗口待解码码块的平坦任务参数
type windowBlockTask struct {
	block        *packetBlock
	intersection image.Rectangle
	orientation  bandOrientation
	comp         uint16
	precision    int
	scale        float64
	cacheable    bool
}

// selectRegionBlocks 标记区域重建不需要的码块，仍解析其包头但不保存码字位置
// 入参: layout 分量分区, region 缩小后的目标区域, reduce 丢弃的分辨率级数
func selectRegionBlocks(layout *componentLayout, region image.Rectangle, reduce int) {
	top := layout.coding.levels - reduce
	region = region.Intersect(layout.resolutions[top].bounds)
	if region == layout.resolutions[top].bounds {
		return
	}
	for level := len(layout.resolutions) - 1; level >= 0; level-- {
		resolution := &layout.resolutions[level]
		var window image.Rectangle
		if level <= top && !region.Empty() {
			window = region
			if level > 0 {
				window = waveletWindow(region, resolution.bounds, layout.coding.reversible)
			}
		}
		for p := range resolution.precincts {
			for b := range resolution.precincts[p].bands {
				band := &resolution.precincts[p].bands[b]
				area := window
				if level > 0 {
					area = subbandBounds(window, 0, band.orientation)
				}
				for k := range band.blocks {
					band.blocks[k].discard = !band.blocks[k].bounds.Overlaps(area)
				}
			}
		}
		if level <= top {
			region = reduceBounds(window, 1)
		}
	}
}

// reconstructRegion 只重建目标区域及小波提升所需的邻域，复用分桶池、小波工作池与低频码块缓存
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 精度, use32 是否使用32位样本缓冲, region 区域, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: tileSamples 区域样本, error 错误信息
func reconstructRegion(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, use32 bool, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) (tileSamples, error) {
	if err := ctx.Err(); err != nil {
		return tileSamples{}, err
	}
	result := tileSamples{bounds: region.Intersect(layout.bounds)}
	if precision < 1 || precision > 62 || (layout.coding.reversible && quant.kind != 0) {
		return tileSamples{}, FormatError("component precision or quantization")
	}
	if result.bounds.Empty() {
		return result, nil
	}
	var err error
	if layout.coding.reversible {
		if use32 {
			result.int32s, err = reconstructWindow53[int32](ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, workers, pool, blockCache)
		} else {
			result.integers, err = reconstructWindow53[int64](ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, workers, pool, blockCache)
		}
	} else if use32 {
		result.float32s, err = reconstructWindow97F32(ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, workers, pool, blockCache)
	} else {
		result.floats, err = reconstructWindow97(ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, workers, pool, blockCache)
	}
	if err != nil {
		return tileSamples{}, err
	}
	result.pooled = true
	return result, nil
}

// reconstructRegionsMulti 合并同构多分量区域窗口重建，统一同级码块解码与小波逆变换并发队列
// 入参: ctx Context, source 输入源, layouts 同构分量分区切片, quants 各分量量化参数, precisions 各分量精度, use32 是否使用32位样本缓冲, region 目标区域, workers 并发上限, pool 可复用工作池, blockCache 可选低频码块缓存
// 返回: [4]tileSamples 各分量区域样本, error 错误信息
func reconstructRegionsMulti(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, use32 bool, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([4]tileSamples, error) {
	var results [4]tileSamples
	if err := ctx.Err(); err != nil {
		return results, err
	}
	numComps := len(layouts)
	if numComps == 0 {
		return results, nil
	}
	bounds := region.Intersect(layouts[0].bounds)
	for c := range numComps {
		if precisions[c] < 1 || precisions[c] > 62 || (layouts[c].coding.reversible && quants[c].kind != 0) {
			return results, FormatError("component precision or quantization")
		}
		results[c].bounds = bounds
	}
	if bounds.Empty() {
		return results, nil
	}
	level := layouts[0].coding.levels
	if layouts[0].coding.reversible {
		if use32 {
			planes, err := reconstructWindow53Multi[int32](ctx, source, layouts, quants, precisions, level, bounds, workers, pool, blockCache)
			if err != nil {
				return results, err
			}
			for c := range numComps {
				results[c].int32s = planes[c]
				results[c].pooled = true
			}
			return results, nil
		}
		planes, err := reconstructWindow53Multi[int64](ctx, source, layouts, quants, precisions, level, bounds, workers, pool, blockCache)
		if err != nil {
			return results, err
		}
		for c := range numComps {
			results[c].integers = planes[c]
			results[c].pooled = true
		}
		return results, nil
	}
	if use32 {
		planes, err := reconstructWindow97F32Multi(ctx, source, layouts, quants, precisions, level, bounds, workers, pool, blockCache)
		if err != nil {
			return results, err
		}
		for c := range numComps {
			results[c].float32s = planes[c]
			results[c].pooled = true
		}
		return results, nil
	}
	planes, err := reconstructWindow97Multi(ctx, source, layouts, quants, precisions, level, bounds, workers, pool, blockCache)
	if err != nil {
		return results, err
	}
	for c := range numComps {
		results[c].floats = planes[c]
		results[c].pooled = true
	}
	return results, nil
}

// scatterWindowLow 将上一级低频窗口原地搬移到当前级偶坐标并清空其余位置
// 入参: ctx Context, work 当前窗口缓冲, low 上一级低频边界, window 当前窗口边界
// 返回: error 错误信息
func scatterWindowLow[T waveletSample](ctx context.Context, work []T, low, window image.Rectangle) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	lowW, lowH := low.Dx(), low.Dy()
	clear(work[lowW*lowH:])
	if lowW == 0 || lowH == 0 {
		return nil
	}
	winW := window.Dx()
	xShift := 2*low.Min.X - window.Min.X
	for y := low.Max.Y - 1; y >= low.Min.Y; y-- {
		if (low.Max.Y-1-y)&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		srcBase := (y - low.Min.Y) * lowW
		dstBase := (2*y-window.Min.Y)*winW + xShift
		if dstBase >= srcBase+lowW {
			src := work[srcBase : srcBase+lowW]
			dst := work[dstBase : dstBase+lowW*2-1]
			d := dst
			k := 0
			for ; k+4 < lowW && len(d) >= 8; k, d = k+4, d[8:] {
				d[0] = src[k]
				d[2] = src[k+1]
				d[4] = src[k+2]
				d[6] = src[k+3]
			}
			for ; k < lowW; k++ {
				dst[k*2] = src[k]
			}
			clear(src)
			continue
		}
		for x := lowW - 1; x >= 0; x-- {
			from := srcBase + x
			to := dstBase + x*2
			value := work[from]
			work[from] = 0
			work[to] = value
		}
	}
	return nil
}

// cropWindowArea 将小波重建窗口裁剪为紧凑的目标区域行布局
// 入参: ctx Context, work 窗口样本缓冲, window 重建窗口, area 目标区域
// 返回: error 错误信息
func cropWindowArea[T waveletSample](ctx context.Context, work []T, window, area image.Rectangle) error {
	if window == area {
		return nil
	}
	winW := window.Dx()
	areaW := area.Dx()
	xShift := area.Min.X - window.Min.X
	for y := area.Min.Y; y < area.Max.Y; y++ {
		if (y-area.Min.Y)&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		from := (y-window.Min.Y)*winW + xShift
		to := (y - area.Min.Y) * areaW
		copy(work[to:to+areaW], work[from:from+areaW])
	}
	return nil
}

// reconstructWindow53Multi 合并同构多分量逐级执行行主序原地5/3可逆窗口重建
// 入参: ctx Context, source 输入源, layouts 同构分量分区切片, quants 各分量量化参数, precisions 各分量精度, level 分辨率级, region 目标区域, workers 并发上限, pool 可复用工作池, blockCache 可选低频码块缓存
// 返回: [4][]T 各分量区域样本, error 错误信息
func reconstructWindow53Multi[T int32 | int64](ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, level int, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([4][]T, error) {
	var planes [4][]T
	if err := ctx.Err(); err != nil {
		return planes, err
	}
	if region.Empty() {
		return planes, nil
	}
	numComps := len(layouts)
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	elemBytes := sampleElemBytes[T]()
	maxSamples := uint64(^uint(0)>>1) / elemBytes
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layouts[0].bounds, layouts[0].coding.levels-current), true)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedMul(uint64(window.Dx()), uint64(window.Dy()), maxSamples)
		if err != nil {
			return planes, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	nWorkers := 1
	if workers > 1 && uint64(numComps)*uint64(maxW)*uint64(maxH) >= 4096 {
		nWorkers = resolveWorkers(workers)
	}
	success := false
	defer func() {
		if !success {
			for c := range numComps {
				if planes[c] != nil {
					releaseWaveletWork(planes[c])
					planes[c] = nil
				}
			}
		}
	}()
	for c := range numComps {
		planes[c] = acquireWaveletWork[T](int(count))
	}
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	var works [4][]T
	for current := 0; current <= level; current++ {
		area := regions[current]
		if area.Empty() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return planes, err
		}
		window := area
		var low image.Rectangle
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layouts[0].bounds, layouts[0].coding.levels-current), true)
			low = reduceBounds(window, 1)
		}
		winN := window.Dx() * window.Dy()
		for c := range numComps {
			works[c] = planes[c][:winN]
		}
		if current > 0 && numComps >= 2 && nWorkers >= 2 && uint64(winN) >= 4096 {
			if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
				for c := start; c < end; c++ {
					if err := scatterWindowLow(wctx, works[c], low, window); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				return planes, err
			}
		} else {
			for c := range numComps {
				if err := scatterWindowLow(ctx, works[c], low, window); err != nil {
					return planes, err
				}
			}
		}
		if err := loadWindowBandsMulti(ctx, source, layouts, quants, precisions, current, window, works[:numComps], workers, pool, blockCache); err != nil {
			return planes, err
		}
		if current > 0 {
			if uint64(winN) < waveletParallelSamples && nWorkers >= 2 && numComps >= 2 && uint64(numComps)*uint64(winN) >= 4096 {
				if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
					for c := start; c < end; c++ {
						if err := inverseWindow53(wctx, nil, works[c], window, 1); err != nil {
							return err
						}
						if err := cropWindowArea(wctx, works[c], window, area); err != nil {
							return err
						}
					}
					return nil
				}); err != nil {
					return planes, err
				}
				continue
			}
			stageWorkers := 1
			if nWorkers > 1 && uint64(numComps)*uint64(winN) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow53Multi(ctx, pool, works[:numComps], window, stageWorkers); err != nil {
				return planes, err
			}
		}
		if window != area {
			if numComps >= 2 && nWorkers >= 2 && uint64(area.Dx())*uint64(area.Dy()) >= 4096 {
				if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
					for c := start; c < end; c++ {
						if err := cropWindowArea(wctx, works[c], window, area); err != nil {
							return err
						}
					}
					return nil
				}); err != nil {
					return planes, err
				}
			} else {
				for c := range numComps {
					if err := cropWindowArea(ctx, works[c], window, area); err != nil {
						return planes, err
					}
				}
			}
		}
	}
	regN := region.Dx() * region.Dy()
	for c := range numComps {
		planes[c] = planes[c][:regN]
	}
	success = true
	return planes, nil
}

// reconstructWindow97F32Multi 合并同构多分量逐级执行行主序原地float32 9/7不可逆窗口重建
// 入参: ctx Context, source 输入源, layouts 同构分量分区切片, quants 各分量量化参数, precisions 各分量精度, level 分辨率级, region 目标区域, workers 并发上限, pool 可复用工作池, blockCache 可选低频码块缓存
// 返回: [4][]float32 各分量区域样本, error 错误信息
func reconstructWindow97F32Multi(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, level int, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([4][]float32, error) {
	var planes [4][]float32
	if err := ctx.Err(); err != nil {
		return planes, err
	}
	if region.Empty() {
		return planes, nil
	}
	numComps := len(layouts)
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	maxSamples := uint64(^uint(0)>>1) / 4
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layouts[0].bounds, layouts[0].coding.levels-current), false)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedMul(uint64(window.Dx()), uint64(window.Dy()), maxSamples)
		if err != nil {
			return planes, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	nWorkers := 1
	if workers > 1 && uint64(numComps)*uint64(maxW)*uint64(maxH) >= 4096 {
		nWorkers = resolveWorkers(workers)
	}
	success := false
	defer func() {
		if !success {
			for c := range numComps {
				if planes[c] != nil {
					releaseFloat32Slice(planes[c])
					planes[c] = nil
				}
			}
		}
	}()
	for c := range numComps {
		planes[c] = acquireFloat32Slice(int(count), false)
	}
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	var works [4][]float32
	for current := 0; current <= level; current++ {
		area := regions[current]
		if area.Empty() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return planes, err
		}
		window := area
		var low image.Rectangle
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layouts[0].bounds, layouts[0].coding.levels-current), false)
			low = reduceBounds(window, 1)
		}
		winN := window.Dx() * window.Dy()
		for c := range numComps {
			works[c] = planes[c][:winN]
		}
		if current > 0 && numComps >= 2 && nWorkers >= 2 && uint64(winN) >= 4096 {
			if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
				for c := start; c < end; c++ {
					if err := scatterWindowLow(wctx, works[c], low, window); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				return planes, err
			}
		} else {
			for c := range numComps {
				if err := scatterWindowLow(ctx, works[c], low, window); err != nil {
					return planes, err
				}
			}
		}
		if err := loadWindowBandsMulti(ctx, source, layouts, quants, precisions, current, window, works[:numComps], workers, pool, blockCache); err != nil {
			return planes, err
		}
		if current > 0 {
			if uint64(winN) < waveletParallelSamples && nWorkers >= 2 && numComps >= 2 && uint64(numComps)*uint64(winN) >= 4096 {
				if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
					for c := start; c < end; c++ {
						if err := inverseWindow97F32(wctx, nil, works[c], window, 1); err != nil {
							return err
						}
						if err := cropWindowArea(wctx, works[c], window, area); err != nil {
							return err
						}
					}
					return nil
				}); err != nil {
					return planes, err
				}
				continue
			}
			stageWorkers := 1
			if nWorkers > 1 && uint64(numComps)*uint64(winN) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow97F32Multi(ctx, pool, works[:numComps], window, stageWorkers); err != nil {
				return planes, err
			}
		}
		if window != area {
			if numComps >= 2 && nWorkers >= 2 && uint64(area.Dx())*uint64(area.Dy()) >= 4096 {
				if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
					for c := start; c < end; c++ {
						if err := cropWindowArea(wctx, works[c], window, area); err != nil {
							return err
						}
					}
					return nil
				}); err != nil {
					return planes, err
				}
			} else {
				for c := range numComps {
					if err := cropWindowArea(ctx, works[c], window, area); err != nil {
						return planes, err
					}
				}
			}
		}
	}
	regN := region.Dx() * region.Dy()
	for c := range numComps {
		planes[c] = planes[c][:regN]
	}
	success = true
	return planes, nil
}

// reconstructWindow97Multi 合并同构多分量逐级执行行主序原地float64 9/7不可逆窗口重建
// 入参: ctx Context, source 输入源, layouts 同构分量分区切片, quants 各分量量化参数, precisions 各分量精度, level 分辨率级, region 目标区域, workers 并发上限, pool 可复用工作池, blockCache 可选低频码块缓存
// 返回: [4][]float64 各分量区域样本, error 错误信息
func reconstructWindow97Multi(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, level int, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([4][]float64, error) {
	var planes [4][]float64
	if err := ctx.Err(); err != nil {
		return planes, err
	}
	if region.Empty() {
		return planes, nil
	}
	numComps := len(layouts)
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	maxSamples := uint64(^uint(0)>>1) / 8
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layouts[0].bounds, layouts[0].coding.levels-current), false)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedMul(uint64(window.Dx()), uint64(window.Dy()), maxSamples)
		if err != nil {
			return planes, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	nWorkers := 1
	if workers > 1 && uint64(numComps)*uint64(maxW)*uint64(maxH) >= 4096 {
		nWorkers = resolveWorkers(workers)
	}
	success := false
	defer func() {
		if !success {
			for c := range numComps {
				if planes[c] != nil {
					releaseWaveletWork(planes[c])
					planes[c] = nil
				}
			}
		}
	}()
	for c := range numComps {
		planes[c] = acquireWaveletWork[float64](int(count))
	}
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	var works [4][]float64
	for current := 0; current <= level; current++ {
		area := regions[current]
		if area.Empty() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return planes, err
		}
		window := area
		var low image.Rectangle
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layouts[0].bounds, layouts[0].coding.levels-current), false)
			low = reduceBounds(window, 1)
		}
		winN := window.Dx() * window.Dy()
		for c := range numComps {
			works[c] = planes[c][:winN]
		}
		if current > 0 && numComps >= 2 && nWorkers >= 2 && uint64(winN) >= 4096 {
			if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
				for c := start; c < end; c++ {
					if err := scatterWindowLow(wctx, works[c], low, window); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				return planes, err
			}
		} else {
			for c := range numComps {
				if err := scatterWindowLow(ctx, works[c], low, window); err != nil {
					return planes, err
				}
			}
		}
		if err := loadWindowBandsMulti(ctx, source, layouts, quants, precisions, current, window, works[:numComps], workers, pool, blockCache); err != nil {
			return planes, err
		}
		if current > 0 {
			if uint64(winN) < waveletParallelSamples && nWorkers >= 2 && numComps >= 2 && uint64(numComps)*uint64(winN) >= 4096 {
				if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
					for c := start; c < end; c++ {
						if err := inverseWindow97(wctx, nil, works[c], window, 1); err != nil {
							return err
						}
						if err := cropWindowArea(wctx, works[c], window, area); err != nil {
							return err
						}
					}
					return nil
				}); err != nil {
					return planes, err
				}
				continue
			}
			stageWorkers := 1
			if nWorkers > 1 && uint64(numComps)*uint64(winN) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow97Multi(ctx, pool, works[:numComps], window, stageWorkers); err != nil {
				return planes, err
			}
		}
		if window != area {
			if numComps >= 2 && nWorkers >= 2 && uint64(area.Dx())*uint64(area.Dy()) >= 4096 {
				if err := pool.dispatchPure(ctx, min(nWorkers, numComps), numComps, func(wctx context.Context, _, start, end int) error {
					for c := start; c < end; c++ {
						if err := cropWindowArea(wctx, works[c], window, area); err != nil {
							return err
						}
					}
					return nil
				}); err != nil {
					return planes, err
				}
			} else {
				for c := range numComps {
					if err := cropWindowArea(ctx, works[c], window, area); err != nil {
						return planes, err
					}
				}
			}
		}
	}
	regN := region.Dx() * region.Dy()
	for c := range numComps {
		planes[c] = planes[c][:regN]
	}
	success = true
	return planes, nil
}

// loadWindowBandsMulti 将多分量当前分辨率级与窗口相交的码块合并为单一并发任务队列解码写回
// 入参: ctx Context, source 输入源, layouts 各分量分区, quants 各分量量化参数, precisions 各分量精度, level 分辨率级, window 重建窗口, works 各分量样本缓冲, workers 并发上限, pool 持久化工作池，可为nil, blockCache 可选低频码块缓存
// 返回: error 错误信息
func loadWindowBandsMulti[T waveletSample](ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, level int, window image.Rectangle, works [][]T, workers int, pool *waveletPool, blockCache *regionBlockCache) error {
	var work decodeWork
	var taskBuf [96]windowBlockTask
	tasks := taskBuf[:0]
	elemBytes := sampleElemBytes[T]()
	topLevel := layouts[0].coding.levels
	for c := range layouts {
		layout := &layouts[c]
		quant := quants[c]
		precision := precisions[c]
		data := works[c]
		for _, precinct := range layout.resolutions[level].precincts {
			for _, band := range precinct.bands {
				area := window
				index := 0
				if level > 0 {
					area = subbandBounds(window, 0, band.orientation)
					index = 3*(level-1) + int(band.orientation)
				}
				step, err := quant.step(index, topLevel)
				if err != nil {
					return err
				}
				scale := quantizationScale(precision, band.orientation, step)
				bandPrec := band.maxPlanes - int(layout.roi)
				for i := range band.blocks {
					if i&63 == 63 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					block := &band.blocks[i]
					intersection := block.bounds.Intersect(area)
					if intersection.Empty() || len(block.segments) == 0 || block.segments[0].retained == 0 {
						continue
					}
					if blockCache != nil {
						if cached, ok := blockCache.get(block); ok {
							copyCachedWindowBlock(cached, block.bounds, intersection, level, band.orientation, window, data)
							cached.unref()
							continue
						}
					}
					if err := work.add(source, block); err != nil {
						return err
					}
					blockBytes := uint64(block.bounds.Dx()*block.bounds.Dy()) * elemBytes
					cacheable := blockCache != nil && level < topLevel && blockCache.canAccept(level, blockBytes)
					tasks = append(tasks, windowBlockTask{
						block:        block,
						intersection: intersection,
						orientation:  band.orientation,
						comp:         uint16(c),
						precision:    bandPrec,
						scale:        scale,
						cacheable:    cacheable,
					})
				}
			}
		}
	}
	if len(tasks) == 0 {
		return ctx.Err()
	}
	return work.runTasksWithPool(ctx, pool, workers, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		c := int(task.comp)
		layout := &layouts[c]
		decoded, err := decodePacketBlockWithScratch(wctx, source, task.block, task.orientation, layout.coding.style, layout.roi, task.precision, scratch, reuseBlock)
		if err != nil {
			return err
		}
		if task.cacheable && blockCache.canAccept(level, uint64(decoded.width*decoded.height)*elemBytes) {
			entry := buildCachedBlock[T](decoded, level, task.scale)
			copyCachedWindowBlock(entry, task.block.bounds, task.intersection, level, task.orientation, window, works[c])
			if !blockCache.put(task.block, entry) {
				entry.release()
			}
			return nil
		}
		storeWindowBlockCoefficients(decoded, task.block.bounds, task.intersection, level, task.orientation, window, layout.coding.reversible, task.scale, works[c])
		return nil
	})
}

// waveletWindow 扩展目标区域，包含小波提升计算所需的相邻样本
// 入参: region 目标区域, bounds 当前分辨率边界, reversible 是否5/3变换
// 返回: image.Rectangle 工作区域
func waveletWindow(region, bounds image.Rectangle, reversible bool) image.Rectangle {
	margin := int64(4)
	if reversible {
		margin = 2
	}
	return image.Rect(int(max(int64(bounds.Min.X), int64(region.Min.X)-margin)), int(max(int64(bounds.Min.Y), int64(region.Min.Y)-margin)),
		int(min(int64(bounds.Max.X), int64(region.Max.X)+margin)), int(min(int64(bounds.Max.Y), int64(region.Max.Y)+margin)))
}

// reconstructWindow53 复用分桶池与持久化工作池逐级执行行主序原地5/3可逆窗口重建
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, region 目标区域, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: []T 区域样本, error 错误信息
func reconstructWindow53[T int32 | int64](ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([]T, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if region.Empty() {
		return nil, nil
	}
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	elemBytes := sampleElemBytes[T]()
	maxSamples := uint64(^uint(0)>>1) / elemBytes
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), true)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedMul(uint64(window.Dx()), uint64(window.Dy()), maxSamples)
		if err != nil {
			return nil, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	nWorkers := 1
	if workers > 1 && uint64(maxW)*uint64(maxH) >= waveletParallelSamples {
		nWorkers = resolveWorkers(workers)
	}
	data := acquireWaveletWork[T](int(count))
	success := false
	defer func() {
		if !success {
			releaseWaveletWork(data)
		}
	}()
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for current := 0; current <= level; current++ {
		area := regions[current]
		if area.Empty() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		window := area
		var low image.Rectangle
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), true)
			low = reduceBounds(window, 1)
		}
		work := data[:window.Dx()*window.Dy()]
		clear(work[low.Dx()*low.Dy():])
		for y := low.Max.Y - 1; y >= low.Min.Y; y-- {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for x := low.Max.X - 1; x >= low.Min.X; x-- {
				from := (y-low.Min.Y)*low.Dx() + x - low.Min.X
				to := (2*y-window.Min.Y)*window.Dx() + 2*x - window.Min.X
				value := work[from]
				work[from] = 0
				work[to] = value
			}
		}
		if err := loadWindowBands(ctx, source, layout, quant, precision, current, window, work, workers, pool, blockCache); err != nil {
			return nil, err
		}
		if current > 0 {
			stageWorkers := 1
			if nWorkers > 1 && uint64(window.Dx())*uint64(window.Dy()) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow53(ctx, pool, work, window, stageWorkers); err != nil {
				return nil, err
			}
		}
		if window != area {
			for y := area.Min.Y; y < area.Max.Y; y++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				from := (y-window.Min.Y)*window.Dx() + area.Min.X - window.Min.X
				to := (y - area.Min.Y) * area.Dx()
				copy(work[to:to+area.Dx()], work[from:from+area.Dx()])
			}
		}
	}
	success = true
	return data[:region.Dx()*region.Dy()], nil
}

// reconstructWindow97F32 复用分桶池与持久化工作池逐级执行行主序原地float32 9/7不可逆窗口重建
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, region 目标区域, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: []float32 区域样本, error 错误信息
func reconstructWindow97F32(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if region.Empty() {
		return nil, nil
	}
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	maxSamples := uint64(^uint(0)>>1) / 4
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), false)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedMul(uint64(window.Dx()), uint64(window.Dy()), maxSamples)
		if err != nil {
			return nil, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	nWorkers := 1
	if workers > 1 && uint64(maxW)*uint64(maxH) >= waveletParallelSamples {
		nWorkers = resolveWorkers(workers)
	}
	data := acquireFloat32Slice(int(count), false)
	success := false
	defer func() {
		if !success {
			releaseFloat32Slice(data)
		}
	}()
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for current := 0; current <= level; current++ {
		area := regions[current]
		if area.Empty() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		window := area
		var low image.Rectangle
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), false)
			low = reduceBounds(window, 1)
		}
		work := data[:window.Dx()*window.Dy()]
		clear(work[low.Dx()*low.Dy():])
		for y := low.Max.Y - 1; y >= low.Min.Y; y-- {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for x := low.Max.X - 1; x >= low.Min.X; x-- {
				from := (y-low.Min.Y)*low.Dx() + x - low.Min.X
				to := (2*y-window.Min.Y)*window.Dx() + 2*x - window.Min.X
				value := work[from]
				work[from] = 0
				work[to] = value
			}
		}
		if err := loadWindowBands(ctx, source, layout, quant, precision, current, window, work, workers, pool, blockCache); err != nil {
			return nil, err
		}
		if current > 0 {
			stageWorkers := 1
			if nWorkers > 1 && uint64(window.Dx())*uint64(window.Dy()) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow97F32(ctx, pool, work, window, stageWorkers); err != nil {
				return nil, err
			}
		}
		if window != area {
			for y := area.Min.Y; y < area.Max.Y; y++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				from := (y-window.Min.Y)*window.Dx() + area.Min.X - window.Min.X
				to := (y - area.Min.Y) * area.Dx()
				copy(work[to:to+area.Dx()], work[from:from+area.Dx()])
			}
		}
	}
	success = true
	return data[:region.Dx()*region.Dy()], nil
}

// reconstructWindow97 复用分桶池与持久化工作池逐级执行行主序原地float64 9/7不可逆窗口重建
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, region 目标区域, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: []float64 区域样本, error 错误信息
func reconstructWindow97(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, region image.Rectangle, workers int, pool *waveletPool, blockCache *regionBlockCache) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if region.Empty() {
		return nil, nil
	}
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	maxSamples := uint64(^uint(0)>>1) / 8
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), false)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedMul(uint64(window.Dx()), uint64(window.Dy()), maxSamples)
		if err != nil {
			return nil, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	nWorkers := 1
	if workers > 1 && uint64(maxW)*uint64(maxH) >= waveletParallelSamples {
		nWorkers = resolveWorkers(workers)
	}
	data := acquireWaveletWork[float64](int(count))
	success := false
	defer func() {
		if !success {
			releaseWaveletWork(data)
		}
	}()
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = acquireWaveletPool(nWorkers)
		defer releaseWaveletPool(pool)
	}
	for current := 0; current <= level; current++ {
		area := regions[current]
		if area.Empty() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		window := area
		var low image.Rectangle
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), false)
			low = reduceBounds(window, 1)
		}
		work := data[:window.Dx()*window.Dy()]
		clear(work[low.Dx()*low.Dy():])
		for y := low.Max.Y - 1; y >= low.Min.Y; y-- {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for x := low.Max.X - 1; x >= low.Min.X; x-- {
				from := (y-low.Min.Y)*low.Dx() + x - low.Min.X
				to := (2*y-window.Min.Y)*window.Dx() + 2*x - window.Min.X
				value := work[from]
				work[from] = 0
				work[to] = value
			}
		}
		if err := loadWindowBands(ctx, source, layout, quant, precision, current, window, work, workers, pool, blockCache); err != nil {
			return nil, err
		}
		if current > 0 {
			stageWorkers := 1
			if nWorkers > 1 && uint64(window.Dx())*uint64(window.Dy()) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow97(ctx, pool, work, window, stageWorkers); err != nil {
				return nil, err
			}
		}
		if window != area {
			for y := area.Min.Y; y < area.Max.Y; y++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				from := (y-window.Min.Y)*window.Dx() + area.Min.X - window.Min.X
				to := (y - area.Min.Y) * area.Dx()
				copy(work[to:to+area.Dx()], work[from:from+area.Dx()])
			}
		}
	}
	success = true
	return data[:region.Dx()*region.Dy()], nil
}

// loadWindowBands 只解码与当前小波窗口相交的码块，命中低频缓存直接复用并复用持久化工作池跳过零系数
// 入参: ctx Context, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, window 重建窗口, data 样本缓冲, workers 并发上限, pool 持久化工作池，可为nil, blockCache 可选低频码块缓存
// 返回: error 错误信息
func loadWindowBands[T waveletSample](ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, window image.Rectangle, data []T, workers int, pool *waveletPool, blockCache *regionBlockCache) error {
	var work decodeWork
	var tasks []windowBlockTask
	topLevel := layout.coding.levels
	elemBytes := sampleElemBytes[T]()
	for _, precinct := range layout.resolutions[level].precincts {
		for _, band := range precinct.bands {
			area := window
			index := 0
			if level > 0 {
				area = subbandBounds(window, 0, band.orientation)
				index = 3*(level-1) + int(band.orientation)
			}
			step, err := quant.step(index, topLevel)
			if err != nil {
				return err
			}
			scale := quantizationScale(precision, band.orientation, step)
			bandPrec := band.maxPlanes - int(layout.roi)
			for i := range band.blocks {
				if i&63 == 63 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				block := &band.blocks[i]
				intersection := block.bounds.Intersect(area)
				if intersection.Empty() || len(block.segments) == 0 || block.segments[0].retained == 0 {
					continue
				}
				if blockCache != nil {
					if cached, ok := blockCache.get(block); ok {
						copyCachedWindowBlock(cached, block.bounds, intersection, level, band.orientation, window, data)
						cached.unref()
						continue
					}
				}
				if err := work.add(source, block); err != nil {
					return err
				}
				blockBytes := uint64(block.bounds.Dx()*block.bounds.Dy()) * elemBytes
				cacheable := blockCache != nil && level < topLevel && blockCache.canAccept(level, blockBytes)
				tasks = append(tasks, windowBlockTask{
					block:        block,
					intersection: intersection,
					orientation:  band.orientation,
					precision:    bandPrec,
					scale:        scale,
					cacheable:    cacheable,
				})
			}
		}
	}
	if len(tasks) == 0 {
		return ctx.Err()
	}
	reversible := layout.coding.reversible
	style := layout.coding.style
	roi := layout.roi
	return work.runTasksWithPool(ctx, pool, workers, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		decoded, err := decodePacketBlockWithScratch(wctx, source, task.block, task.orientation, style, roi, task.precision, scratch, reuseBlock)
		if err != nil {
			return err
		}
		if task.cacheable && blockCache.canAccept(level, uint64(decoded.width*decoded.height)*elemBytes) {
			entry := buildCachedBlock[T](decoded, level, task.scale)
			copyCachedWindowBlock(entry, task.block.bounds, task.intersection, level, task.orientation, window, data)
			if !blockCache.put(task.block, entry) {
				entry.release()
			}
			return nil
		}
		storeWindowBlockCoefficients(decoded, task.block.bounds, task.intersection, level, task.orientation, window, reversible, task.scale, data)
		return nil
	})
}

// buildCachedBlock 从已解码码块构建紧凑系数快照供后续条带复用
// 入参: decoded 已解码码块, level 分辨率级, scale 量化步长
// 返回: *cachedBlock 码块快照
func buildCachedBlock[T waveletSample](decoded *codeBlock, level int, scale float64) *cachedBlock {
	if !decoded.hasSig {
		return &cachedBlock{level: level, allZero: true}
	}
	bw, bh := decoded.width, decoded.height
	n := bw * bh
	entry := &cachedBlock{level: level}
	var zero T
	switch any(zero).(type) {
	case int32:
		buf := acquireInt32Slice(n, true)
		if !fillCachedBlockI32Col(decoded, bw, bh, buf) {
			releaseInt32Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.int32s = buf
		entry.bytes = uint64(cap(buf)) * 4
	case int64:
		buf := acquireInt64Slice(n, true)
		if !fillCachedBlockI64Col(decoded, bw, bh, buf) {
			releaseInt64Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.int64s = buf
		entry.bytes = uint64(cap(buf)) * 8
	case float32:
		buf := acquireFloat32Slice(n, true)
		if !fillCachedBlockF32Col(decoded, bw, bh, scale, buf) {
			releaseFloat32Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.float32s = buf
		entry.bytes = uint64(cap(buf)) * 4
	default:
		buf := acquireFloat64Slice(n, true)
		if !fillCachedBlockF64Col(decoded, bw, bh, scale, buf) {
			releaseFloat64Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.floats = buf
		entry.bytes = uint64(cap(buf)) * 8
	}
	return entry
}

// fillCachedBlockI32Col 直读列打包状态并填充int32码块快照
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dst 目标快照切片
// 返回: bool 是否写入非零系数
func fillCachedBlockI32Col(decoded *codeBlock, bw, bh int, dst []int32) bool {
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	sppEnd := uniformLow && decoded.sppEnd
	var midBit64, unvisMid64 uint64
	if uniformLow {
		if decoded.commonLow > 0 {
			midBit64 = uint64(1) << (decoded.commonLow - 1)
		}
		if sppEnd {
			unvisMid64 = uint64(1) << decoded.commonLow
		}
	}
	midBit32, unvisMid32 := uint32(midBit64), uint32(unvisMid64)
	nonZero := false
	rowWords := (bh + 63) >> 6
	for word := range rowWords {
		wMask := decoded.rowSig[word]
		for wMask != 0 {
			nibble := bits.TrailingZeros64(wMask) >> 2
			wMask &^= uint64(0xf) << (nibble << 2)
			sIdx := word<<4 + nibble
			y := sIdx << 2
			if y >= bh {
				break
			}
			rem := min(4, bh-y)
			rowMask := uint32((1 << uint(rem)) - 1)
			sBase := sIdx*colStride + 1
			cols := colStates[sBase : sBase+bw]
			mStripe0 := sIdx * (bw << 2)
			dst0 := y * bw
			dOff := [4]int{dst0, dst0 + bw, dst0 + bw*2, dst0 + bw*3}
			if decoded.use32 {
				mag32 := decoded.mag32
				if uniformLow {
					for cx, col := range cols {
						sig := (col >> 1) & rowMask
						if sig == 0 {
							continue
						}
						negBits := col >> 9
						visBits := col >> 16
						mCol := mStripe0 + (cx << 2)
						for sig != 0 {
							r := bits.TrailingZeros32(sig)
							sig &= sig - 1
							if v := mag32[mCol+r]; v != 0 {
								mid := midBit32
								if sppEnd && (visBits>>uint(r))&1 == 0 {
									mid = unvisMid32
								}
								val := int32(v | mid)
								neg := -int32((negBits >> uint(r)) & 1)
								dst[dOff[r]+cx] = (val ^ neg) - neg
								nonZero = true
							}
						}
					}
					continue
				}
				for cx, col := range cols {
					sig := (col >> 1) & rowMask
					if sig == 0 {
						continue
					}
					negBits := col >> 9
					mCol := mStripe0 + (cx << 2)
					for sig != 0 {
						r := bits.TrailingZeros32(sig)
						sig &= sig - 1
						mi := mCol + r
						if v := mag32[mi]; v != 0 {
							if low := lowest[mi]; low > 0 {
								v |= uint32(1) << (low - 1)
							}
							val := int32(v)
							neg := -int32((negBits >> uint(r)) & 1)
							dst[dOff[r]+cx] = (val ^ neg) - neg
							nonZero = true
						}
					}
				}
				continue
			}
			mag64 := decoded.magnitude
			for cx, col := range cols {
				sig := (col >> 1) & rowMask
				if sig == 0 {
					continue
				}
				negBits := col >> 9
				visBits := col >> 16
				mCol := mStripe0 + (cx << 2)
				for sig != 0 {
					r := bits.TrailingZeros32(sig)
					sig &= sig - 1
					mi := mCol + r
					if v := mag64[mi]; v != 0 {
						if uniformLow {
							if sppEnd && (visBits>>uint(r))&1 == 0 {
								v |= unvisMid64
							} else {
								v |= midBit64
							}
						} else if low := lowest[mi]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int32(v)
						neg := -int32((negBits >> uint(r)) & 1)
						dst[dOff[r]+cx] = (val ^ neg) - neg
						nonZero = true
					}
				}
			}
		}
	}
	return nonZero
}

// fillCachedBlockI64Col 直读列打包状态并填充int64码块快照
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dst 目标快照切片
// 返回: bool 是否写入非零系数
func fillCachedBlockI64Col(decoded *codeBlock, bw, bh int, dst []int64) bool {
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	sppEnd := uniformLow && decoded.sppEnd
	var midBit64, unvisMid64 uint64
	if uniformLow {
		if decoded.commonLow > 0 {
			midBit64 = uint64(1) << (decoded.commonLow - 1)
		}
		if sppEnd {
			unvisMid64 = uint64(1) << decoded.commonLow
		}
	}
	nonZero := false
	rowWords := (bh + 63) >> 6
	for word := range rowWords {
		wMask := decoded.rowSig[word]
		for wMask != 0 {
			nibble := bits.TrailingZeros64(wMask) >> 2
			wMask &^= uint64(0xf) << (nibble << 2)
			sIdx := word<<4 + nibble
			y := sIdx << 2
			if y >= bh {
				break
			}
			rem := min(4, bh-y)
			rowMask := uint32((1 << uint(rem)) - 1)
			sBase := sIdx*colStride + 1
			cols := colStates[sBase : sBase+bw]
			mStripe0 := sIdx * (bw << 2)
			dst0 := y * bw
			dOff := [4]int{dst0, dst0 + bw, dst0 + bw*2, dst0 + bw*3}
			if decoded.use32 {
				mag32 := decoded.mag32
				for cx, col := range cols {
					sig := (col >> 1) & rowMask
					if sig == 0 {
						continue
					}
					negBits := col >> 9
					visBits := col >> 16
					mCol := mStripe0 + (cx << 2)
					for sig != 0 {
						r := bits.TrailingZeros32(sig)
						sig &= sig - 1
						mi := mCol + r
						if v := uint64(mag32[mi]); v != 0 {
							if uniformLow {
								if sppEnd && (visBits>>uint(r))&1 == 0 {
									v |= unvisMid64
								} else {
									v |= midBit64
								}
							} else if low := lowest[mi]; low > 0 {
								v |= uint64(1) << (low - 1)
							}
							val := int64(v)
							neg := -int64((negBits >> uint(r)) & 1)
							dst[dOff[r]+cx] = (val ^ neg) - neg
							nonZero = true
						}
					}
				}
				continue
			}
			mag64 := decoded.magnitude
			for cx, col := range cols {
				sig := (col >> 1) & rowMask
				if sig == 0 {
					continue
				}
				negBits := col >> 9
				visBits := col >> 16
				mCol := mStripe0 + (cx << 2)
				for sig != 0 {
					r := bits.TrailingZeros32(sig)
					sig &= sig - 1
					mi := mCol + r
					if v := mag64[mi]; v != 0 {
						if uniformLow {
							if sppEnd && (visBits>>uint(r))&1 == 0 {
								v |= unvisMid64
							} else {
								v |= midBit64
							}
						} else if low := lowest[mi]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int64(v)
						neg := -int64((negBits >> uint(r)) & 1)
						dst[dOff[r]+cx] = (val ^ neg) - neg
						nonZero = true
					}
				}
			}
		}
	}
	return nonZero
}

// fillCachedBlockF32Col 直读列打包状态并填充float32码块快照
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, scale 量化步长, dst 目标快照切片
// 返回: bool 是否写入非零系数
func fillCachedBlockF32Col(decoded *codeBlock, bw, bh int, scale float64, dst []float32) bool {
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	sppEnd := uniformLow && decoded.sppEnd
	commonHalf := halfExpTable[decoded.commonLow]
	var unvisHalf float64
	if sppEnd {
		unvisHalf = halfExpTable[decoded.commonLow+1]
	}
	nonZero := false
	rowWords := (bh + 63) >> 6
	for word := range rowWords {
		wMask := decoded.rowSig[word]
		for wMask != 0 {
			nibble := bits.TrailingZeros64(wMask) >> 2
			wMask &^= uint64(0xf) << (nibble << 2)
			sIdx := word<<4 + nibble
			y := sIdx << 2
			if y >= bh {
				break
			}
			rem := min(4, bh-y)
			rowMask := uint32((1 << uint(rem)) - 1)
			sBase := sIdx*colStride + 1
			cols := colStates[sBase : sBase+bw]
			mStripe0 := sIdx * (bw << 2)
			dst0 := y * bw
			dOff := [4]int{dst0, dst0 + bw, dst0 + bw*2, dst0 + bw*3}
			if decoded.use32 {
				mag32 := decoded.mag32
				if uniformLow {
					for cx, col := range cols {
						sig := (col >> 1) & rowMask
						if sig == 0 {
							continue
						}
						negBits := col >> 9
						visBits := col >> 16
						mCol := mStripe0 + (cx << 2)
						for sig != 0 {
							r := bits.TrailingZeros32(sig)
							sig &= sig - 1
							if v := mag32[mCol+r]; v != 0 {
								half := commonHalf
								if sppEnd && (visBits>>uint(r))&1 == 0 {
									half = unvisHalf
								}
								val := float32((float64(v) + half) * scale)
								dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
								nonZero = true
							}
						}
					}
					continue
				}
				for cx, col := range cols {
					sig := (col >> 1) & rowMask
					if sig == 0 {
						continue
					}
					negBits := col >> 9
					mCol := mStripe0 + (cx << 2)
					for sig != 0 {
						r := bits.TrailingZeros32(sig)
						sig &= sig - 1
						mi := mCol + r
						if v := mag32[mi]; v != 0 {
							val := float32((float64(v) + halfExpTable[lowest[mi]]) * scale)
							dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
							nonZero = true
						}
					}
				}
				continue
			}
			mag64 := decoded.magnitude
			for cx, col := range cols {
				sig := (col >> 1) & rowMask
				if sig == 0 {
					continue
				}
				negBits := col >> 9
				visBits := col >> 16
				mCol := mStripe0 + (cx << 2)
				for sig != 0 {
					r := bits.TrailingZeros32(sig)
					sig &= sig - 1
					mi := mCol + r
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						} else if sppEnd && (visBits>>uint(r))&1 == 0 {
							half = unvisHalf
						}
						val := float32((float64(v) + half) * scale)
						dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
						nonZero = true
					}
				}
			}
		}
	}
	return nonZero
}

// fillCachedBlockF64Col 直读列打包状态并填充float64码块快照
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, scale 量化步长, dst 目标快照切片
// 返回: bool 是否写入非零系数
func fillCachedBlockF64Col(decoded *codeBlock, bw, bh int, scale float64, dst []float64) bool {
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	sppEnd := uniformLow && decoded.sppEnd
	commonHalf := halfExpTable[decoded.commonLow]
	var unvisHalf float64
	if sppEnd {
		unvisHalf = halfExpTable[decoded.commonLow+1]
	}
	nonZero := false
	rowWords := (bh + 63) >> 6
	for word := range rowWords {
		wMask := decoded.rowSig[word]
		for wMask != 0 {
			nibble := bits.TrailingZeros64(wMask) >> 2
			wMask &^= uint64(0xf) << (nibble << 2)
			sIdx := word<<4 + nibble
			y := sIdx << 2
			if y >= bh {
				break
			}
			rem := min(4, bh-y)
			rowMask := uint32((1 << uint(rem)) - 1)
			sBase := sIdx*colStride + 1
			cols := colStates[sBase : sBase+bw]
			mStripe0 := sIdx * (bw << 2)
			dst0 := y * bw
			dOff := [4]int{dst0, dst0 + bw, dst0 + bw*2, dst0 + bw*3}
			if decoded.use32 {
				mag32 := decoded.mag32
				if uniformLow {
					for cx, col := range cols {
						sig := (col >> 1) & rowMask
						if sig == 0 {
							continue
						}
						negBits := col >> 9
						visBits := col >> 16
						mCol := mStripe0 + (cx << 2)
						for sig != 0 {
							r := bits.TrailingZeros32(sig)
							sig &= sig - 1
							if v := mag32[mCol+r]; v != 0 {
								half := commonHalf
								if sppEnd && (visBits>>uint(r))&1 == 0 {
									half = unvisHalf
								}
								val := (float64(v) + half) * scale
								dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
								nonZero = true
							}
						}
					}
					continue
				}
				for cx, col := range cols {
					sig := (col >> 1) & rowMask
					if sig == 0 {
						continue
					}
					negBits := col >> 9
					mCol := mStripe0 + (cx << 2)
					for sig != 0 {
						r := bits.TrailingZeros32(sig)
						sig &= sig - 1
						mi := mCol + r
						if v := mag32[mi]; v != 0 {
							val := (float64(v) + halfExpTable[lowest[mi]]) * scale
							dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
							nonZero = true
						}
					}
				}
				continue
			}
			mag64 := decoded.magnitude
			for cx, col := range cols {
				sig := (col >> 1) & rowMask
				if sig == 0 {
					continue
				}
				negBits := col >> 9
				visBits := col >> 16
				mCol := mStripe0 + (cx << 2)
				for sig != 0 {
					r := bits.TrailingZeros32(sig)
					sig &= sig - 1
					mi := mCol + r
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						} else if sppEnd && (visBits>>uint(r))&1 == 0 {
							half = unvisHalf
						}
						val := (float64(v) + half) * scale
						dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
						nonZero = true
					}
				}
			}
		}
	}
	return nonZero
}

// copyCachedWindowBlock 将缓存的码块系数快照按交集写入窗口样本缓冲
// 入参: entry 码块快照, blockBounds 码块边界, intersection 交集区域, level 分辨率级, orientation 子带方向, window 重建窗口, data 目标窗口缓冲
func copyCachedWindowBlock[T waveletSample](entry *cachedBlock, blockBounds, intersection image.Rectangle, level int, orientation bandOrientation, window image.Rectangle, data []T) {
	if entry == nil || entry.allZero {
		return
	}
	count := intersection.Dx()
	if count == 0 {
		return
	}
	bw := blockBounds.Dx()
	winW := window.Dx()
	xShift := intersection.Min.X - blockBounds.Min.X
	if level == 0 {
		dstX := intersection.Min.X - window.Min.X
		switch dst := any(data).(type) {
		case []int32:
			src := entry.int32s
			for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
				srcOff := (y-blockBounds.Min.Y)*bw + xShift
				dstOff := (y-window.Min.Y)*winW + dstX
				copy(dst[dstOff:dstOff+count], src[srcOff:srcOff+count])
			}
		case []int64:
			src := entry.int64s
			for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
				srcOff := (y-blockBounds.Min.Y)*bw + xShift
				dstOff := (y-window.Min.Y)*winW + dstX
				copy(dst[dstOff:dstOff+count], src[srcOff:srcOff+count])
			}
		case []float32:
			src := entry.float32s
			for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
				srcOff := (y-blockBounds.Min.Y)*bw + xShift
				dstOff := (y-window.Min.Y)*winW + dstX
				copy(dst[dstOff:dstOff+count], src[srcOff:srcOff+count])
			}
		case []float64:
			src := entry.floats
			for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
				srcOff := (y-blockBounds.Min.Y)*bw + xShift
				dstOff := (y-window.Min.Y)*winW + dstX
				copy(dst[dstOff:dstOff+count], src[srcOff:srcOff+count])
			}
		}
		return
	}
	ox := int(orientation & 1)
	oy := int(orientation >> 1)
	dstBaseX := intersection.Min.X*2 + ox - window.Min.X
	switch dst := any(data).(type) {
	case []int32:
		src := entry.int32s
		for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
			srcOff := (y-blockBounds.Min.Y)*bw + xShift
			srcRow := src[srcOff : srcOff+count]
			dstOff := (y*2+oy-window.Min.Y)*winW + dstBaseX
			dstRow := dst[dstOff : dstOff+count*2-1]
			d := dstRow
			x := 0
			for ; x+4 < count && len(d) >= 8; x, d = x+4, d[8:] {
				d[0] = srcRow[x]
				d[2] = srcRow[x+1]
				d[4] = srcRow[x+2]
				d[6] = srcRow[x+3]
			}
			for ; x < count; x++ {
				dstRow[x*2] = srcRow[x]
			}
		}
	case []int64:
		src := entry.int64s
		for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
			srcOff := (y-blockBounds.Min.Y)*bw + xShift
			srcRow := src[srcOff : srcOff+count]
			dstOff := (y*2+oy-window.Min.Y)*winW + dstBaseX
			dstRow := dst[dstOff : dstOff+count*2-1]
			d := dstRow
			x := 0
			for ; x+4 < count && len(d) >= 8; x, d = x+4, d[8:] {
				d[0] = srcRow[x]
				d[2] = srcRow[x+1]
				d[4] = srcRow[x+2]
				d[6] = srcRow[x+3]
			}
			for ; x < count; x++ {
				dstRow[x*2] = srcRow[x]
			}
		}
	case []float32:
		src := entry.float32s
		for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
			srcOff := (y-blockBounds.Min.Y)*bw + xShift
			srcRow := src[srcOff : srcOff+count]
			dstOff := (y*2+oy-window.Min.Y)*winW + dstBaseX
			dstRow := dst[dstOff : dstOff+count*2-1]
			d := dstRow
			x := 0
			for ; x+4 < count && len(d) >= 8; x, d = x+4, d[8:] {
				d[0] = srcRow[x]
				d[2] = srcRow[x+1]
				d[4] = srcRow[x+2]
				d[6] = srcRow[x+3]
			}
			for ; x < count; x++ {
				dstRow[x*2] = srcRow[x]
			}
		}
	case []float64:
		src := entry.floats
		for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
			srcOff := (y-blockBounds.Min.Y)*bw + xShift
			srcRow := src[srcOff : srcOff+count]
			dstOff := (y*2+oy-window.Min.Y)*winW + dstBaseX
			dstRow := dst[dstOff : dstOff+count*2-1]
			d := dstRow
			x := 0
			for ; x+4 < count && len(d) >= 8; x, d = x+4, d[8:] {
				d[0] = srcRow[x]
				d[2] = srcRow[x+1]
				d[4] = srcRow[x+2]
				d[6] = srcRow[x+3]
			}
			for ; x < count; x++ {
				dstRow[x*2] = srcRow[x]
			}
		}
	}
}

// storeWindowBlockCoefficients 直读列打包状态将码块交集内显著系数直接写入窗口样本缓冲
// 入参: decoded 已解码码块, blockBounds 码块边界, intersection 交集区域, level 分辨率级, orientation 子带方向, window 重建窗口, reversible 是否可逆变换, scale 量化步长, data 目标窗口缓冲
func storeWindowBlockCoefficients[T waveletSample](decoded *codeBlock, blockBounds, intersection image.Rectangle, level int, orientation bandOrientation, window image.Rectangle, reversible bool, scale float64, data []T) {
	if !decoded.hasSig || intersection.Dx() == 0 {
		return
	}
	storeWindowBlockCoefficientsCol(decoded, blockBounds, intersection, level, orientation, window, reversible, scale, data)
}

// storeWindowBlockCoefficientsCol 直读列打包状态将码块交集内显著系数直接写入窗口缓冲
// 入参: decoded 已解码码块, blockBounds 码块边界, intersection 交集区域, level 目标分辨率级, orientation 子带方向, window 窗口边界, reversible 是否可逆变换, scale 量化步长, data 目标窗口样本切片
func storeWindowBlockCoefficientsCol[T waveletSample](decoded *codeBlock, blockBounds, intersection image.Rectangle, level int, orientation bandOrientation, window image.Rectangle, reversible bool, scale float64, data []T) {
	count := intersection.Dx()
	bw := blockBounds.Dx()
	winW := window.Dx()
	xShift := intersection.Min.X - blockBounds.Min.X
	yStart := intersection.Min.Y - blockBounds.Min.Y
	yEnd := intersection.Max.Y - blockBounds.Min.Y
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	sppEnd := uniformLow && decoded.sppEnd
	commonLow := decoded.commonLow
	ox := int(orientation & 1)
	oy := int(orientation >> 1)
	stepShift := 0
	rowStep := winW
	dstBaseX := intersection.Min.X - window.Min.X
	if level > 0 {
		stepShift = 1
		rowStep = winW * 2
		dstBaseX = intersection.Min.X*2 + ox - window.Min.X
	}
	firstWord, lastWord := yStart>>6, (yEnd-1)>>6
	if reversible {
		var midBit64, unvisMid64 uint64
		if uniformLow {
			if commonLow > 0 {
				midBit64 = uint64(1) << (commonLow - 1)
			}
			if sppEnd {
				unvisMid64 = uint64(1) << commonLow
			}
		}
		midBit32, unvisMid32 := uint32(midBit64), uint32(unvisMid64)
		for word := firstWord; word <= lastWord; word++ {
			wMask := decoded.rowSig[word]
			for wMask != 0 {
				nibble := bits.TrailingZeros64(wMask) >> 2
				wMask &^= uint64(0xf) << (nibble << 2)
				sIdx := word<<4 + nibble
				by := sIdx << 2
				if by+4 <= yStart {
					continue
				}
				if by >= yEnd {
					break
				}
				rLo := max(0, yStart-by)
				rHi := min(4, yEnd-by)
				rowMask := ((uint32(1) << uint(rHi)) - 1) &^ ((uint32(1) << uint(rLo)) - 1)
				sBase := sIdx*colStride + xShift + 1
				cols := colStates[sBase : sBase+count]
				var dRowBase int
				if level > 0 {
					dRowBase = ((blockBounds.Min.Y+by)*2+oy-window.Min.Y)*winW + dstBaseX
				} else {
					dRowBase = (blockBounds.Min.Y+by-window.Min.Y)*winW + dstBaseX
				}
				mStripe0 := sIdx*(bw<<2) + (xShift << 2)
				dOff := [4]int{dRowBase, dRowBase + rowStep, dRowBase + rowStep*2, dRowBase + rowStep*3}
				if decoded.use32 {
					mag32 := decoded.mag32
					if uniformLow {
						for cx, col := range cols {
							sig := (col >> 1) & rowMask
							if sig == 0 {
								continue
							}
							negBits := col >> 9
							visBits := col >> 16
							mCol := mStripe0 + (cx << 2)
							for sig != 0 {
								r := bits.TrailingZeros32(sig)
								sig &= sig - 1
								if v := mag32[mCol+r]; v != 0 {
									mid := midBit32
									if sppEnd && (visBits>>uint(r))&1 == 0 {
										mid = unvisMid32
									}
									val := int64(v | mid)
									neg := -int64((negBits >> uint(r)) & 1)
									data[dOff[r]+cx<<stepShift] = T((val ^ neg) - neg)
								}
							}
						}
						continue
					}
					for cx, col := range cols {
						sig := (col >> 1) & rowMask
						if sig == 0 {
							continue
						}
						negBits := col >> 9
						mCol := mStripe0 + (cx << 2)
						for sig != 0 {
							r := bits.TrailingZeros32(sig)
							sig &= sig - 1
							mi := mCol + r
							if v := mag32[mi]; v != 0 {
								if low := lowest[mi]; low > 0 {
									v |= uint32(1) << (low - 1)
								}
								val := int64(v)
								neg := -int64((negBits >> uint(r)) & 1)
								data[dOff[r]+cx<<stepShift] = T((val ^ neg) - neg)
							}
						}
					}
					continue
				}
				mag64 := decoded.magnitude
				for cx, col := range cols {
					sig := (col >> 1) & rowMask
					if sig == 0 {
						continue
					}
					negBits := col >> 9
					visBits := col >> 16
					mCol := mStripe0 + (cx << 2)
					for sig != 0 {
						r := bits.TrailingZeros32(sig)
						sig &= sig - 1
						mi := mCol + r
						if v := mag64[mi]; v != 0 {
							if uniformLow {
								if sppEnd && (visBits>>uint(r))&1 == 0 {
									v |= unvisMid64
								} else {
									v |= midBit64
								}
							} else if low := lowest[mi]; low > 0 {
								v |= uint64(1) << (low - 1)
							}
							val := int64(v)
							neg := -int64((negBits >> uint(r)) & 1)
							data[dOff[r]+cx<<stepShift] = T((val ^ neg) - neg)
						}
					}
				}
			}
		}
		return
	}
	commonHalf := halfExpTable[commonLow]
	var unvisHalf float64
	if sppEnd {
		unvisHalf = halfExpTable[commonLow+1]
	}
	for word := firstWord; word <= lastWord; word++ {
		wMask := decoded.rowSig[word]
		for wMask != 0 {
			nibble := bits.TrailingZeros64(wMask) >> 2
			wMask &^= uint64(0xf) << (nibble << 2)
			sIdx := word<<4 + nibble
			by := sIdx << 2
			if by+4 <= yStart {
				continue
			}
			if by >= yEnd {
				break
			}
			rLo := max(0, yStart-by)
			rHi := min(4, yEnd-by)
			rowMask := ((uint32(1) << uint(rHi)) - 1) &^ ((uint32(1) << uint(rLo)) - 1)
			sBase := sIdx*colStride + xShift + 1
			cols := colStates[sBase : sBase+count]
			var dRowBase int
			if level > 0 {
				dRowBase = ((blockBounds.Min.Y+by)*2+oy-window.Min.Y)*winW + dstBaseX
			} else {
				dRowBase = (blockBounds.Min.Y+by-window.Min.Y)*winW + dstBaseX
			}
			mStripe0 := sIdx*(bw<<2) + (xShift << 2)
			dOff := [4]int{dRowBase, dRowBase + rowStep, dRowBase + rowStep*2, dRowBase + rowStep*3}
			if decoded.use32 {
				mag32 := decoded.mag32
				if uniformLow {
					for cx, col := range cols {
						sig := (col >> 1) & rowMask
						if sig == 0 {
							continue
						}
						negBits := col >> 9
						visBits := col >> 16
						mCol := mStripe0 + (cx << 2)
						for sig != 0 {
							r := bits.TrailingZeros32(sig)
							sig &= sig - 1
							if v := mag32[mCol+r]; v != 0 {
								half := commonHalf
								if sppEnd && (visBits>>uint(r))&1 == 0 {
									half = unvisHalf
								}
								val := (float64(v) + half) * scale
								data[dOff[r]+cx<<stepShift] = T(math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63)))
							}
						}
					}
					continue
				}
				for cx, col := range cols {
					sig := (col >> 1) & rowMask
					if sig == 0 {
						continue
					}
					negBits := col >> 9
					mCol := mStripe0 + (cx << 2)
					for sig != 0 {
						r := bits.TrailingZeros32(sig)
						sig &= sig - 1
						mi := mCol + r
						if v := mag32[mi]; v != 0 {
							val := (float64(v) + halfExpTable[lowest[mi]]) * scale
							data[dOff[r]+cx<<stepShift] = T(math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63)))
						}
					}
				}
				continue
			}
			mag64 := decoded.magnitude
			for cx, col := range cols {
				sig := (col >> 1) & rowMask
				if sig == 0 {
					continue
				}
				negBits := col >> 9
				visBits := col >> 16
				mCol := mStripe0 + (cx << 2)
				for sig != 0 {
					r := bits.TrailingZeros32(sig)
					sig &= sig - 1
					mi := mCol + r
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						} else if sppEnd && (visBits>>uint(r))&1 == 0 {
							half = unvisHalf
						}
						val := (float64(v) + half) * scale
						data[dOff[r]+cx<<stepShift] = T(math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63)))
					}
				}
			}
		}
	}
}

// inverseWindow53 使用多核工作池与AVX2/NEON水平及垂直SIMD对交错系数执行单级二维5/3逆变换
// 入参: ctx Context, pool 持久化工作池, data 交错样本, window 窗口, workers 并发数
// 返回: error 错误信息
func inverseWindow53[T int32 | int64](ctx context.Context, pool *waveletPool, data []T, window image.Rectangle, workers int) error {
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		active := min(workers, max(1, h/4))
		if d32, ok := any(data).([]int32); ok && w >= 10 && h >= 4 {
			if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, _, start, end int) error {
				y := start
				for ; y+4 <= end; y += 4 {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					simdWaveletRows53InverseInterleaved4I32(d32[y*w:], w, w, originX)
				}
				for ; y < end; y++ {
					if err := wctx.Err(); err != nil {
						return err
					}
					wavelet53Inverse(d32[y*w:(y+1)*w], originX)
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if d32, ok := any(data).([]int32); ok && w >= 16 {
			slots := 1
			if active > 1 && h > 1 && pool != nil {
				slots = min(active, h, pool.capacity())
			}
			work := acquireInt32Slice(slots*w, false)
			defer releaseInt32Slice(work)
			if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				scratch := work[id*w : (id+1)*w]
				for y := start; y < end; y++ {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					waveletRow53InverseInterleavedI32(d32[y*w:(y+1)*w], scratch, originX)
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				wavelet53Inverse(data[y*w:(y+1)*w], originX)
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
	if h == 1 && originY&1 == 0 {
		return ctx.Err()
	}
	colStrip := min(max(64, ((w/max(1, workers))+15)&^15), w)
	blocks := (w + colStrip - 1) / colStrip
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * colStrip
			cols := min(colStrip, w-x0)
			if d32, ok := any(data).([]int32); ok {
				liftCols53InverseI32(d32[x0:], w, cols, h, originY)
			} else {
				liftCols53RowMajorI64(any(data).([]int64)[x0:], w, cols, h, originY, true)
			}
		}
		return wctx.Err()
	})
}

// inverseWindow97F32 使用多核工作池与AVX2/NEON水平及垂直SIMD对交错系数执行单级float32二维9/7逆变换
// 入参: ctx Context, pool 持久化工作池, data 交错样本, window 窗口, workers 并发数
// 返回: error 错误信息
func inverseWindow97F32(ctx context.Context, pool *waveletPool, data []float32, window image.Rectangle, workers int) error {
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		active := min(workers, max(1, h/4))
		if w >= 16 {
			slots := 1
			if active > 1 && h > 1 && pool != nil {
				slots = min(active, h, pool.capacity())
			}
			work := acquireFloat32Slice(slots*w, false)
			defer releaseFloat32Slice(work)
			if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				scratch := work[id*w : (id+1)*w]
				for y := start; y < end; y++ {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					waveletRow97InverseInterleavedF32(data[y*w:(y+1)*w], scratch, originX)
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				wavelet97InverseF32(data[y*w:(y+1)*w], originX)
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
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
	colStrip := min(max(64, ((w/max(1, workers))+15)&^15), w)
	blocks := (w + colStrip - 1) / colStrip
	even := originY & 1
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * colStrip
			cols := min(colStrip, w-x0)
			for y := range h {
				scale := liftScale32
				if (y&1)^even != 0 {
					scale = invLiftScale32
				}
				row := data[y*w+x0 : y*w+x0+cols]
				simdScaleCopyRowF32(row, row, scale)
			}
			liftCols97PairF32(data[x0:], w, cols, h, even, -liftDelta32, -liftGamma32)
			liftCols97PairF32(data[x0:], w, cols, h, even, -liftBeta32, -liftAlpha32)
		}
		return wctx.Err()
	})
}

// inverseWindow97 使用多核工作池与AVX2/NEON水平及垂直SIMD对交错系数执行单级float64二维9/7逆变换
// 入参: ctx Context, pool 持久化工作池, data 交错样本, window 窗口, workers 并发数
// 返回: error 错误信息
func inverseWindow97(ctx context.Context, pool *waveletPool, data []float64, window image.Rectangle, workers int) error {
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		active := min(workers, max(1, h/4))
		if w >= 8 {
			slots := 1
			if active > 1 && h > 1 && pool != nil {
				slots = min(active, h, pool.capacity())
			}
			work := acquireFloat64Slice(slots*w, false)
			defer releaseFloat64Slice(work)
			if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
				scratch := work[id*w : (id+1)*w]
				for y := start; y < end; y++ {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					waveletRow97InverseInterleavedF64(data[y*w:(y+1)*w], scratch, originX)
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if err := pool.dispatchPure(ctx, active, h, func(wctx context.Context, id, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				wavelet97Inverse(data[y*w:(y+1)*w], originX)
			}
			return wctx.Err()
		}); err != nil {
			return err
		}
	}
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
			wavelet97Inverse(data[x:x+1], originY)
		}
		return ctx.Err()
	}
	colStrip := min(max(64, ((w/max(1, workers))+15)&^15), w)
	blocks := (w + colStrip - 1) / colStrip
	even := originY & 1
	return pool.dispatchPure(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * colStrip
			cols := min(colStrip, w-x0)
			for y := range h {
				scale := liftScale
				if (y&1)^even != 0 {
					scale = invLiftScale
				}
				row := data[y*w+x0 : y*w+x0+cols]
				simdScaleCopyRowF64(row, row, scale)
			}
			liftCols97PairF64(data[x0:], w, cols, h, even, -liftDelta, -liftGamma)
			liftCols97PairF64(data[x0:], w, cols, h, even, -liftBeta, -liftAlpha)
		}
		return wctx.Err()
	})
}

// inverseWindow53Multi 合并多分量交错窗口单级二维5/3逆变换，减少行列同步屏障并放大并行条带数
// 入参: ctx Context, pool 持久化工作池, planes 各分量交错窗口样本, window 窗口, workers 并发数
// 返回: error 错误信息
func inverseWindow53Multi[T int32 | int64](ctx context.Context, pool *waveletPool, planes [][]T, window image.Rectangle, workers int) error {
	count := len(planes)
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	_, isI32 := any(planes[0]).([]int32)
	if w > 1 || originX&1 != 0 {
		totalRows := count * h
		active := min(workers, max(1, totalRows/4))
		if isI32 && w >= 10 && h >= 4 {
			if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, _, start, end int) error {
				c, y := start/h, start%h
				for rem := end - start; rem > 0; {
					take := min(rem, h-y)
					d32 := any(planes[c]).([]int32)
					k := 0
					for ; k+4 <= take; k += 4 {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						simdWaveletRows53InverseInterleaved4I32(d32[(y+k)*w:], w, w, originX)
					}
					for ; k < take; k++ {
						if err := wctx.Err(); err != nil {
							return err
						}
						rowY := y + k
						wavelet53Inverse(d32[rowY*w:(rowY+1)*w], originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if isI32 && w >= 16 {
			slots := 1
			if active > 1 && totalRows > 1 && pool != nil {
				slots = min(active, totalRows, pool.capacity())
			}
			work := acquireInt32Slice(slots*w, false)
			defer releaseInt32Slice(work)
			if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := work[id*w : (id+1)*w]
				c, y := start/h, start%h
				for rem := end - start; rem > 0; {
					take := min(rem, h-y)
					d32 := any(planes[c]).([]int32)
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						waveletRow53InverseInterleavedI32(d32[rowY*w:(rowY+1)*w], scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, _, start, end int) error {
			c, y := start/h, start%h
			for rem := end - start; rem > 0; {
				take := min(rem, h-y)
				data := planes[c]
				for k := range take {
					if k&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					rowY := y + k
					wavelet53Inverse(data[rowY*w:(rowY+1)*w], originX)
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
	if h == 1 && originY&1 == 0 {
		return ctx.Err()
	}
	colStrip := min(max(64, (((count*w)/max(1, workers))+15)&^15), 256, w)
	blocks := (w + colStrip - 1) / colStrip
	totalBlocks := count * blocks
	return pool.dispatchPure(ctx, min(workers, totalBlocks), totalBlocks, func(wctx context.Context, _, start, end int) error {
		c, blk := start/blocks, start%blocks
		for rem := end - start; rem > 0; {
			take := min(rem, blocks-blk)
			data := planes[c]
			for k := range take {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := (blk + k) * colStrip
				cols := min(colStrip, w-x0)
				if isI32 {
					liftCols53InverseI32(any(data).([]int32)[x0:], w, cols, h, originY)
				} else {
					liftCols53RowMajorI64(any(data).([]int64)[x0:], w, cols, h, originY, true)
				}
			}
			rem -= take
			c++
			blk = 0
		}
		return wctx.Err()
	})
}

// inverseWindow97F32Multi 合并多分量交错窗口单级float32二维9/7逆变换，减少行列同步屏障并放大并行条带数
// 入参: ctx Context, pool 持久化工作池, planes 各分量交错窗口样本, window 窗口, workers 并发数
// 返回: error 错误信息
func inverseWindow97F32Multi(ctx context.Context, pool *waveletPool, planes [][]float32, window image.Rectangle, workers int) error {
	count := len(planes)
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		totalRows := count * h
		active := min(workers, max(1, totalRows/4))
		if w >= 16 {
			slots := 1
			if active > 1 && totalRows > 1 && pool != nil {
				slots = min(active, totalRows, pool.capacity())
			}
			work := acquireFloat32Slice(slots*w, false)
			defer releaseFloat32Slice(work)
			if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := work[id*w : (id+1)*w]
				c, y := start/h, start%h
				for rem := end - start; rem > 0; {
					take := min(rem, h-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						waveletRow97InverseInterleavedF32(data[rowY*w:(rowY+1)*w], scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, _, start, end int) error {
			c, y := start/h, start%h
			for rem := end - start; rem > 0; {
				take := min(rem, h-y)
				data := planes[c]
				for k := range take {
					if k&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					rowY := y + k
					wavelet97InverseF32(data[rowY*w:(rowY+1)*w], originX)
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
	if h == 1 {
		if originY&1 == 0 {
			return ctx.Err()
		}
		for c := range count {
			data := planes[c]
			for x := range w {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				data[x] *= 0.5
			}
		}
		return ctx.Err()
	}
	colStrip := min(max(64, (((count*w)/max(1, workers))+15)&^15), 256, w)
	blocks := (w + colStrip - 1) / colStrip
	totalBlocks := count * blocks
	even := originY & 1
	return pool.dispatchPure(ctx, min(workers, totalBlocks), totalBlocks, func(wctx context.Context, _, start, end int) error {
		c, blk := start/blocks, start%blocks
		for rem := end - start; rem > 0; {
			take := min(rem, blocks-blk)
			data := planes[c]
			for k := range take {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := (blk + k) * colStrip
				cols := min(colStrip, w-x0)
				for y := range h {
					scale := liftScale32
					if (y&1)^even != 0 {
						scale = invLiftScale32
					}
					row := data[y*w+x0 : y*w+x0+cols]
					simdScaleCopyRowF32(row, row, scale)
				}
				liftCols97PairF32(data[x0:], w, cols, h, even, -liftDelta32, -liftGamma32)
				liftCols97PairF32(data[x0:], w, cols, h, even, -liftBeta32, -liftAlpha32)
			}
			rem -= take
			c++
			blk = 0
		}
		return wctx.Err()
	})
}

// inverseWindow97Multi 合并多分量交错窗口单级float64二维9/7逆变换，减少行列同步屏障并放大并行条带数
// 入参: ctx Context, pool 持久化工作池, planes 各分量交错窗口样本, window 窗口, workers 并发数
// 返回: error 错误信息
func inverseWindow97Multi(ctx context.Context, pool *waveletPool, planes [][]float64, window image.Rectangle, workers int) error {
	count := len(planes)
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		totalRows := count * h
		active := min(workers, max(1, totalRows/4))
		if w >= 8 {
			slots := 1
			if active > 1 && totalRows > 1 && pool != nil {
				slots = min(active, totalRows, pool.capacity())
			}
			work := acquireFloat64Slice(slots*w, false)
			defer releaseFloat64Slice(work)
			if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, id, start, end int) error {
				scratch := work[id*w : (id+1)*w]
				c, y := start/h, start%h
				for rem := end - start; rem > 0; {
					take := min(rem, h-y)
					data := planes[c]
					for k := range take {
						if k&31 == 0 {
							if err := wctx.Err(); err != nil {
								return err
							}
						}
						rowY := y + k
						waveletRow97InverseInterleavedF64(data[rowY*w:(rowY+1)*w], scratch, originX)
					}
					rem -= take
					c++
					y = 0
				}
				return wctx.Err()
			}); err != nil {
				return err
			}
		} else if err := pool.dispatchPure(ctx, active, totalRows, func(wctx context.Context, _, start, end int) error {
			c, y := start/h, start%h
			for rem := end - start; rem > 0; {
				take := min(rem, h-y)
				data := planes[c]
				for k := range take {
					if k&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					rowY := y + k
					wavelet97Inverse(data[rowY*w:(rowY+1)*w], originX)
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
	if h == 1 {
		if originY&1 == 0 {
			return ctx.Err()
		}
		for c := range count {
			data := planes[c]
			for x := range w {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				wavelet97Inverse(data[x:x+1], originY)
			}
		}
		return ctx.Err()
	}
	colStrip := min(max(64, (((count*w)/max(1, workers))+15)&^15), 256, w)
	blocks := (w + colStrip - 1) / colStrip
	totalBlocks := count * blocks
	even := originY & 1
	return pool.dispatchPure(ctx, min(workers, totalBlocks), totalBlocks, func(wctx context.Context, _, start, end int) error {
		c, blk := start/blocks, start%blocks
		for rem := end - start; rem > 0; {
			take := min(rem, blocks-blk)
			data := planes[c]
			for k := range take {
				if err := wctx.Err(); err != nil {
					return err
				}
				x0 := (blk + k) * colStrip
				cols := min(colStrip, w-x0)
				for y := range h {
					scale := liftScale
					if (y&1)^even != 0 {
						scale = invLiftScale
					}
					row := data[y*w+x0 : y*w+x0+cols]
					simdScaleCopyRowF64(row, row, scale)
				}
				liftCols97PairF64(data[x0:], w, cols, h, even, -liftDelta, -liftGamma)
				liftCols97PairF64(data[x0:], w, cols, h, even, -liftBeta, -liftAlpha)
			}
			rem -= take
			c++
			blk = 0
		}
		return wctx.Err()
	})
}

// ReadSamples 将同一行的连续样本复制到目标切片，校验失败时不修改目标
// 入参: dst 目标切片, x 分量起始横坐标, y 分量行坐标
// 返回: error 错误信息
func (c *Component) ReadSamples(dst []int64, x, y int) error {
	data, err := c.sampleSpan(x, y, len(dst))
	if err != nil {
		return err
	}
	if len(dst) == 0 {
		return nil
	}
	_ = dst[len(dst)-1]
	_ = data[len(dst)*c.width-1]
	if !c.info.Signed {
		switch c.width {
		case 1:
			for i, b := range data {
				dst[i] = int64(b)
			}
		case 2:
			for i := range dst {
				dst[i] = int64(binary.LittleEndian.Uint16(data[2*i:]))
			}
		case 4:
			for i := range dst {
				dst[i] = int64(binary.LittleEndian.Uint32(data[4*i:]))
			}
		case 8:
			for i := range dst {
				dst[i] = int64(binary.LittleEndian.Uint64(data[8*i:]))
			}
		}
		return nil
	}
	shift := 64 - c.info.Precision
	switch c.width {
	case 1:
		for i, b := range data {
			dst[i] = int64(uint64(b)<<shift) >> shift
		}
	case 2:
		for i := range dst {
			dst[i] = int64(uint64(binary.LittleEndian.Uint16(data[2*i:]))<<shift) >> shift
		}
	case 4:
		for i := range dst {
			dst[i] = int64(uint64(binary.LittleEndian.Uint32(data[4*i:]))<<shift) >> shift
		}
	case 8:
		for i := range dst {
			dst[i] = int64(binary.LittleEndian.Uint64(data[8*i:])<<shift) >> shift
		}
	}
	return nil
}

// ReadRowUint8 读取分量指定行的无符号8位样本，底层为无符号连续字节平面时直接整行复制
// y为分量网格行坐标，最多读取min(len(dst), Bounds().Dx())个样本并返回实际读取数
// 有符号分量自动加1<<(Precision-1)偏移转为无符号范围，精度超过8位或行越界时返回错误且不修改dst
// 入参: dst 目标字节切片, y 分量行坐标
// 返回: int 实际读取样本数, error 错误信息
func (c *Component) ReadRowUint8(dst []byte, y int) (int, error) {
	if c == nil {
		return 0, fmt.Errorf("nil component")
	}
	b := c.bounds
	if y < b.Min.Y || y >= b.Max.Y {
		return 0, fmt.Errorf("sample row %d out of bounds [%d, %d)", y, b.Min.Y, b.Max.Y)
	}
	if c.info.Precision == 0 || c.info.Precision > 8 {
		return 0, fmt.Errorf("component precision %d exceeds uint8", c.info.Precision)
	}
	n := min(len(dst), b.Dx())
	if n == 0 {
		return 0, nil
	}
	s := c.storage
	offset := (y-s.Min.Y)*c.stride + b.Min.X - s.Min.X
	src := c.data[offset : offset+n]
	if !c.info.Signed {
		copy(dst[:n], src)
		return n, nil
	}
	signBit := byte(1) << (c.info.Precision - 1)
	mask := byte((uint16(1) << c.info.Precision) - 1)
	out := dst[:n]
	_ = out[n-1]
	if c.info.Precision == 8 {
		for i, v := range src {
			out[i] = v ^ 0x80
		}
		return n, nil
	}
	for i, v := range src {
		out[i] = (v ^ signBit) & mask
	}
	return n, nil
}

// ReadRowUint16 读取分量指定行的无符号16位样本
// y为分量网格行坐标，最多读取min(len(dst), Bounds().Dx())个样本并返回实际读取数
// 有符号分量自动加1<<(Precision-1)偏移转为无符号范围，精度超过16位或行越界时返回错误且不修改dst
// 入参: dst 目标16位无符号切片, y 分量行坐标
// 返回: int 实际读取样本数, error 错误信息
func (c *Component) ReadRowUint16(dst []uint16, y int) (int, error) {
	if c == nil {
		return 0, fmt.Errorf("nil component")
	}
	b := c.bounds
	if y < b.Min.Y || y >= b.Max.Y {
		return 0, fmt.Errorf("sample row %d out of bounds [%d, %d)", y, b.Min.Y, b.Max.Y)
	}
	if c.info.Precision == 0 || c.info.Precision > 16 {
		return 0, fmt.Errorf("component precision %d exceeds uint16", c.info.Precision)
	}
	n := min(len(dst), b.Dx())
	if n == 0 {
		return 0, nil
	}
	s := c.storage
	offset := ((y-s.Min.Y)*c.stride + b.Min.X - s.Min.X) * c.width
	src := c.data[offset : offset+n*c.width]
	out := dst[:n]
	_ = out[n-1]
	if !c.info.Signed {
		if c.width == 1 {
			for i, v := range src {
				out[i] = uint16(v)
			}
			return n, nil
		}
		_ = src[n*2-1]
		i := 0
		for ; i+4 <= n; i += 4 {
			out[i] = binary.LittleEndian.Uint16(src[i*2:])
			out[i+1] = binary.LittleEndian.Uint16(src[i*2+2:])
			out[i+2] = binary.LittleEndian.Uint16(src[i*2+4:])
			out[i+3] = binary.LittleEndian.Uint16(src[i*2+6:])
		}
		for ; i < n; i++ {
			out[i] = binary.LittleEndian.Uint16(src[i*2:])
		}
		return n, nil
	}
	signBit := uint16(1) << (c.info.Precision - 1)
	mask := uint16((uint32(1) << c.info.Precision) - 1)
	if c.width == 1 {
		for i, v := range src {
			out[i] = (uint16(v) ^ signBit) & mask
		}
		return n, nil
	}
	_ = src[n*2-1]
	if c.info.Precision == 16 {
		for i := range out {
			out[i] = binary.LittleEndian.Uint16(src[i*2:]) ^ 0x8000
		}
		return n, nil
	}
	for i := range out {
		out[i] = (binary.LittleEndian.Uint16(src[i*2:]) ^ signBit) & mask
	}
	return n, nil
}

// WriteSamples 写入同一行的连续样本，校验失败时不修改分量
// 入参: src 样本切片, x 分量起始横坐标, y 分量行坐标
// 返回: error 错误信息
func (c *Component) WriteSamples(src []int64, x, y int) error {
	data, err := c.sampleSpan(x, y, len(src))
	if err != nil {
		return err
	}
	lo, hi := sampleRange(c.info)
	for _, value := range src {
		if value < lo || value > hi {
			return fmt.Errorf("sample %d outside [%d, %d]", value, lo, hi)
		}
	}
	switch c.width {
	case 1:
		for i, value := range src {
			data[i] = byte(value)
		}
	case 2:
		for i, value := range src {
			binary.LittleEndian.PutUint16(data[2*i:], uint16(value))
		}
	case 4:
		for i, value := range src {
			binary.LittleEndian.PutUint32(data[4*i:], uint32(value))
		}
	case 8:
		for i, value := range src {
			binary.LittleEndian.PutUint64(data[8*i:], uint64(value))
		}
	}
	return nil
}

// sampleSpan 校验行内范围并定位连续样本存储
// 入参: x 起始横坐标, y 行坐标, count 样本数
// 返回: []byte 存储范围, error 错误信息
func (c *Component) sampleSpan(x, y, count int) ([]byte, error) {
	b := c.bounds
	if y < b.Min.Y || y >= b.Max.Y || x < b.Min.X || x > b.Max.X || count > b.Max.X-x {
		return nil, fmt.Errorf("sample span out of bounds")
	}
	s := c.storage
	offset := ((y-s.Min.Y)*c.stride + x - s.Min.X) * c.width
	return c.data[offset : offset+count*c.width], nil
}

// readRowInt32 整行读取样本并应用直流偏移到int32目标切片
// 入参: dst 目标切片, x 起始横坐标, y 行坐标, offset 直流偏移量
// 返回: error 错误信息
func (c *Component) readRowInt32(dst []int32, x, y int, offset int32) error {
	data, err := c.sampleSpan(x, y, len(dst))
	if err != nil {
		return err
	}
	if len(dst) == 0 {
		return nil
	}
	_ = dst[len(dst)-1]
	if !c.info.Signed {
		switch c.width {
		case 1:
			for i, b := range data {
				dst[i] = int32(b) - offset
			}
		case 2:
			for i := range dst {
				dst[i] = int32(binary.LittleEndian.Uint16(data[2*i:])) - offset
			}
		case 4:
			for i := range dst {
				dst[i] = int32(binary.LittleEndian.Uint32(data[4*i:])) - offset
			}
		default:
			for i := range dst {
				dst[i] = int32(binary.LittleEndian.Uint64(data[8*i:])) - offset
			}
		}
		return nil
	}
	shift := 64 - c.info.Precision
	switch c.width {
	case 1:
		for i, b := range data {
			dst[i] = int32(int64(uint64(b)<<shift)>>shift) - offset
		}
	case 2:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint16(data[2*i:]))
			dst[i] = int32(int64(v<<shift)>>shift) - offset
		}
	case 4:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint32(data[4*i:]))
			dst[i] = int32(int64(v<<shift)>>shift) - offset
		}
	default:
		for i := range dst {
			v := binary.LittleEndian.Uint64(data[8*i:])
			dst[i] = int32(int64(v<<shift)>>shift) - offset
		}
	}
	return nil
}

// readRowInt64 整行读取样本并应用直流偏移到int64目标切片
// 入参: dst 目标切片, x 起始横坐标, y 行坐标, offset 直流偏移量
// 返回: error 错误信息
func (c *Component) readRowInt64(dst []int64, x, y int, offset int64) error {
	data, err := c.sampleSpan(x, y, len(dst))
	if err != nil {
		return err
	}
	if len(dst) == 0 {
		return nil
	}
	_ = dst[len(dst)-1]
	if !c.info.Signed {
		switch c.width {
		case 1:
			for i, b := range data {
				dst[i] = int64(b) - offset
			}
		case 2:
			for i := range dst {
				dst[i] = int64(binary.LittleEndian.Uint16(data[2*i:])) - offset
			}
		case 4:
			for i := range dst {
				dst[i] = int64(binary.LittleEndian.Uint32(data[4*i:])) - offset
			}
		default:
			for i := range dst {
				dst[i] = int64(binary.LittleEndian.Uint64(data[8*i:])) - offset
			}
		}
		return nil
	}
	shift := 64 - c.info.Precision
	switch c.width {
	case 1:
		for i, b := range data {
			dst[i] = int64(uint64(b)<<shift)>>shift - offset
		}
	case 2:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint16(data[2*i:]))
			dst[i] = int64(v<<shift)>>shift - offset
		}
	case 4:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint32(data[4*i:]))
			dst[i] = int64(v<<shift)>>shift - offset
		}
	default:
		for i := range dst {
			v := binary.LittleEndian.Uint64(data[8*i:])
			dst[i] = int64(v<<shift)>>shift - offset
		}
	}
	return nil
}

// readRowFloat64 整行读取样本并应用直流偏移到float64目标切片
// 入参: dst 目标切片, x 起始横坐标, y 行坐标, offset 直流偏移量
// 返回: error 错误信息
func (c *Component) readRowFloat64(dst []float64, x, y int, offset int64) error {
	data, err := c.sampleSpan(x, y, len(dst))
	if err != nil {
		return err
	}
	if len(dst) == 0 {
		return nil
	}
	_ = dst[len(dst)-1]
	if !c.info.Signed {
		fOff := float64(offset)
		switch c.width {
		case 1:
			for i, b := range data {
				dst[i] = float64(b) - fOff
			}
		case 2:
			for i := range dst {
				dst[i] = float64(binary.LittleEndian.Uint16(data[2*i:])) - fOff
			}
		case 4:
			for i := range dst {
				dst[i] = float64(int64(binary.LittleEndian.Uint32(data[4*i:])) - offset)
			}
		default:
			for i := range dst {
				dst[i] = float64(int64(binary.LittleEndian.Uint64(data[8*i:])) - offset)
			}
		}
		return nil
	}
	shift := 64 - c.info.Precision
	switch c.width {
	case 1:
		for i, b := range data {
			dst[i] = float64(int64(uint64(b)<<shift)>>shift - offset)
		}
	case 2:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint16(data[2*i:]))
			dst[i] = float64(int64(v<<shift)>>shift - offset)
		}
	case 4:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint32(data[4*i:]))
			dst[i] = float64(int64(v<<shift)>>shift - offset)
		}
	default:
		for i := range dst {
			v := binary.LittleEndian.Uint64(data[8*i:])
			dst[i] = float64(int64(v<<shift)>>shift - offset)
		}
	}
	return nil
}

// readRowFloat32 整行读取样本并应用直流偏移到float32目标切片
// 入参: dst 目标切片, x 起始横坐标, y 行坐标, offset 直流偏移量
// 返回: error 错误信息
func (c *Component) readRowFloat32(dst []float32, x, y int, offset int64) error {
	data, err := c.sampleSpan(x, y, len(dst))
	if err != nil {
		return err
	}
	if len(dst) == 0 {
		return nil
	}
	_ = dst[len(dst)-1]
	if !c.info.Signed {
		fOff := float32(offset)
		switch c.width {
		case 1:
			for i, b := range data {
				dst[i] = float32(b) - fOff
			}
		case 2:
			for i := range dst {
				dst[i] = float32(binary.LittleEndian.Uint16(data[2*i:])) - fOff
			}
		case 4:
			for i := range dst {
				dst[i] = float32(int64(binary.LittleEndian.Uint32(data[4*i:])) - offset)
			}
		default:
			for i := range dst {
				dst[i] = float32(int64(binary.LittleEndian.Uint64(data[8*i:])) - offset)
			}
		}
		return nil
	}
	shift := 64 - c.info.Precision
	switch c.width {
	case 1:
		for i, b := range data {
			dst[i] = float32(int64(uint64(b)<<shift)>>shift - offset)
		}
	case 2:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint16(data[2*i:]))
			dst[i] = float32(int64(v<<shift)>>shift - offset)
		}
	case 4:
		for i := range dst {
			v := uint64(binary.LittleEndian.Uint32(data[4*i:]))
			dst[i] = float32(int64(v<<shift)>>shift - offset)
		}
	default:
		for i := range dst {
			v := binary.LittleEndian.Uint64(data[8*i:])
			dst[i] = float32(int64(v<<shift)>>shift - offset)
		}
	}
	return nil
}
