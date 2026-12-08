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
	"encoding/binary"
	"fmt"
	"image"
	"math/bits"
)

// windowBlockTask 保存区域窗口待解码码块的平坦任务参数
type windowBlockTask struct {
	block        *packetBlock
	intersection image.Rectangle
	orientation  bandOrientation
	precision    int
	scale        float64
	memory       uint64
	cacheable    bool
}

// ReadSamples 将同一行的连续样本复制到目标切片，校验失败时不修改目标
// 入参: dst 目标切片, x 分量起始横坐标, y 分量行坐标
// 返回: error 错误信息
func (c *Component) ReadSamples(dst []int64, x, y int) error {
	data, err := c.sampleSpan(x, y, len(dst))
	if err != nil {
		return err
	}
	switch c.width {
	case 1:
		for i := range dst {
			dst[i] = int64(data[i])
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
	if c.info.Signed {
		shift := 64 - c.info.Precision
		for i, value := range dst {
			dst[i] = value << shift >> shift
		}
	}
	return nil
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
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 精度, useInt32 是否使用32位样本缓冲, region 区域, limits 资源限制, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: tileSamples 区域样本, error 错误信息
func reconstructRegion(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, useInt32 bool, region image.Rectangle, limits Limits, workers int, pool *waveletPool, blockCache *regionBlockCache) (tileSamples, error) {
	if err := ctx.Err(); err != nil {
		return tileSamples{}, err
	}
	result := tileSamples{bounds: region.Intersect(layout.bounds)}
	if precision < 1 || precision > 38 || (layout.coding.reversible && quant.kind != 0) {
		return tileSamples{}, FormatError("component precision or quantization")
	}
	if result.bounds.Empty() {
		return result, nil
	}
	var err error
	if layout.coding.reversible {
		if useInt32 {
			result.int32s, err = reconstructWindow53[int32](ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, limits.normalized(), workers, pool, blockCache)
		} else {
			result.integers, err = reconstructWindow53[int64](ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, limits.normalized(), workers, pool, blockCache)
		}
	} else {
		result.floats, err = reconstructWindow97(ctx, source, layout, quant, precision, layout.coding.levels, result.bounds, limits.normalized(), workers, pool, blockCache)
	}
	if err != nil {
		return tileSamples{}, err
	}
	result.pooled = true
	return result, nil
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

// planWindowWork 在内存预算内规划区域窗口小波的并发数、列分块宽度及单Goroutine缓冲大小
// 入参: maxW 最大窗口宽度, maxH 最大窗口高度, elemBytes 单元素字节数, budget 可用工作内存字节数, workers 并发上限
// 返回: int 并发数, int 列分块宽度, int 单Goroutine缓冲元素数
func planWindowWork(maxW, maxH int, elemBytes, budget uint64, workers int) (int, int, int) {
	if maxW <= 0 || maxH <= 0 {
		return 1, 1, 0
	}
	nWorkers := 1
	if workers > 1 && uint64(maxW)*uint64(maxH) >= waveletParallelSamples {
		nWorkers = workers
	}
	strip := min(waveletColStrip, maxW)
	colStride := maxH
	if strip > 1 {
		colStride = maxH | 1
	}
	perWorker := strip * colStride
	if nWorkers > 1 && uint64(nWorkers)*uint64(perWorker)*elemBytes > budget {
		nWorkers = max(1, int(budget/(uint64(perWorker)*elemBytes)))
	}
	if nWorkers == 1 && uint64(perWorker)*elemBytes > budget {
		strip = max(1, int((budget/elemBytes)/uint64(maxH|1)))
		if strip == 1 {
			colStride = maxH
		}
		perWorker = strip * colStride
	}
	return nWorkers, strip, perWorker
}

// reconstructWindow53 复用分桶池与持久化工作池逐级执行5/3可逆窗口重建
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, region 目标区域, limits 资源限制, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: []T 区域样本, error 错误信息
func reconstructWindow53[T int32 | int64](ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, region image.Rectangle, limits Limits, workers int, pool *waveletPool, blockCache *regionBlockCache) ([]T, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if region.Empty() {
		return nil, nil
	}
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	elemBytes := sampleElemBytes[T]()
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), true)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedProduct("region samples", uint64(window.Dx()), uint64(window.Dy()), min(limits.MaxSamples, uint64(^uint(0)>>1)/elemBytes))
		if err != nil {
			return nil, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	baseMemory, err := checkedProduct("region wavelet memory", count+uint64(maxH), elemBytes, limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	dataMem := count * elemBytes
	workBudget := limits.MaxMemoryBytes - dataMem
	waveletWorkers := resolveWorkers(workers)
	nWorkers, strip, perWorker := planWindowWork(maxW, maxH, elemBytes, workBudget, waveletWorkers)
	workMem := uint64(nWorkers) * uint64(perWorker) * elemBytes
	if workMem > workBudget {
		nWorkers, strip, perWorker = 1, 1, maxH
		workMem = uint64(maxH) * elemBytes
	}
	bandBudget := limits.MaxMemoryBytes - max(baseMemory, dataMem+workMem)
	data := acquireWaveletWork[T](int(count))
	success := false
	defer func() {
		if !success {
			releaseWaveletWork(data)
		}
	}()
	var workBuf []T
	if perWorker > 0 {
		workBuf = acquireWaveletWork[T](nWorkers * perWorker)
		defer releaseWaveletWork(workBuf)
	}
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = newWaveletPool(nWorkers)
		defer pool.close()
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
		if err := loadWindowBands(ctx, source, layout, quant, precision, current, window, work, bandBudget, workers, blockCache); err != nil {
			return nil, err
		}
		if current > 0 {
			stageWorkers := 1
			if nWorkers > 1 && uint64(window.Dx())*uint64(window.Dy()) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow53(ctx, pool, work, window, workBuf, perWorker, strip, stageWorkers); err != nil {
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

// reconstructWindow97 复用分桶池与持久化工作池逐级执行9/7不可逆窗口重建
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, region 目标区域, limits 资源限制, workers 并发上限, pool 可复用小波工作池, blockCache 可选低频码块缓存
// 返回: []float64 区域样本, error 错误信息
func reconstructWindow97(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, region image.Rectangle, limits Limits, workers int, pool *waveletPool, blockCache *regionBlockCache) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if region.Empty() {
		return nil, nil
	}
	var regions [33]image.Rectangle
	count, maxW, maxH := uint64(0), 0, 0
	for current, area := level, region; current >= 0 && !area.Empty(); current-- {
		regions[current] = area
		window := area
		if current > 0 {
			window = waveletWindow(area, reduceBounds(layout.bounds, layout.coding.levels-current), false)
			maxW = max(maxW, window.Dx())
			maxH = max(maxH, window.Dy())
		}
		samples, err := checkedProduct("region samples", uint64(window.Dx()), uint64(window.Dy()), min(limits.MaxSamples, uint64(^uint(0)>>1)/8))
		if err != nil {
			return nil, err
		}
		count = max(count, samples)
		area = reduceBounds(window, 1)
	}
	baseMemory, err := checkedProduct("region wavelet memory", count+uint64(maxH), 8, limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	dataMem := count * 8
	workBudget := limits.MaxMemoryBytes - dataMem
	waveletWorkers := resolveWorkers(workers)
	nWorkers, strip, perWorker := planWindowWork(maxW, maxH, 8, workBudget, waveletWorkers)
	workMem := uint64(nWorkers) * uint64(perWorker) * 8
	if workMem > workBudget {
		nWorkers, strip, perWorker = 1, 1, maxH
		workMem = uint64(maxH) * 8
	}
	bandBudget := limits.MaxMemoryBytes - max(baseMemory, dataMem+workMem)
	data := acquireWaveletWork[float64](int(count))
	success := false
	defer func() {
		if !success {
			releaseWaveletWork(data)
		}
	}()
	var workBuf []float64
	if perWorker > 0 {
		workBuf = acquireWaveletWork[float64](nWorkers * perWorker)
		defer releaseWaveletWork(workBuf)
	}
	if nWorkers > 1 && (pool == nil || pool.capacity() < nWorkers) {
		pool = newWaveletPool(nWorkers)
		defer pool.close()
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
		if err := loadWindowBands(ctx, source, layout, quant, precision, current, window, work, bandBudget, workers, blockCache); err != nil {
			return nil, err
		}
		if current > 0 {
			stageWorkers := 1
			if nWorkers > 1 && uint64(window.Dx())*uint64(window.Dy()) >= waveletParallelSamples {
				stageWorkers = nWorkers
			}
			if err := inverseWindow97(ctx, pool, work, window, workBuf, perWorker, strip, stageWorkers); err != nil {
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

// loadWindowBands 只解码与当前小波窗口相交的码块，命中低频缓存直接复用并跳过零系数
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, level 分辨率级, window 重建窗口, data 样本缓冲, memory 码块内存预算, workers 并发上限, blockCache 可选低频码块缓存
// 返回: error 错误信息
func loadWindowBands[T waveletSample](ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, level int, window image.Rectangle, data []T, memory uint64, workers int, blockCache *regionBlockCache) error {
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
				if err := ctx.Err(); err != nil {
					return err
				}
				block := &band.blocks[i]
				intersection := block.bounds.Intersect(area)
				if intersection.Empty() || len(block.segments) == 0 || block.segments[0].retained == 0 {
					continue
				}
				if blockCache != nil {
					if cached, ok := blockCache.get(block); ok {
						copyCachedWindowBlock(cached, block.bounds, intersection, level, band.orientation, window, data)
						continue
					}
				}
				need, err := work.add(source, block, memory)
				if err != nil {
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
					memory:       need,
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
	return work.runTasks(ctx, workers, memory, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		decoded, err := decodePacketBlockWithScratch(wctx, source, task.block, task.orientation, style, roi, task.precision, task.memory, scratch, reuseBlock)
		if err != nil {
			return err
		}
		if task.cacheable && blockCache.canAccept(level, uint64(decoded.width*decoded.height)*elemBytes) {
			entry := buildCachedBlock[T](decoded, level, task.scale)
			copyCachedWindowBlock(entry, task.block.bounds, task.intersection, level, task.orientation, window, data)
			if !blockCache.put(task.block, entry) {
				entry.release()
			}
			return wctx.Err()
		}
		storeWindowBlockCoefficients(decoded, task.block.bounds, task.intersection, level, task.orientation, window, reversible, task.scale, data)
		return wctx.Err()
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
	flags, lowest := decoded.flags, decoded.lowest
	rowWords := (bh + 63) >> 6
	var zero T
	switch any(zero).(type) {
	case int32:
		buf := acquireInt32Slice(n, true)
		nonZero := false
		if decoded.use32 {
			mag32 := decoded.mag32
			for word := range rowWords {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					y := word<<6 + bit
					if y >= bh {
						break
					}
					srcRow := y * bw
					fRow := flags[srcRow : srcRow+bw]
					mRow := mag32[srcRow : srcRow+bw]
					lRow := lowest[srcRow : srcRow+bw]
					dstRow := buf[srcRow : srcRow+bw]
					for x, flag := range fRow {
						if flag&blockSignificant == 0 {
							continue
						}
						v := mRow[x]
						if v == 0 {
							continue
						}
						if low := lRow[x]; low > 0 {
							v |= uint32(1) << (low - 1)
						}
						val := int32(v)
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x] = val
						nonZero = true
					}
				}
			}
		} else {
			mag64 := decoded.magnitude
			for word := range rowWords {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					y := word<<6 + bit
					if y >= bh {
						break
					}
					srcRow := y * bw
					fRow := flags[srcRow : srcRow+bw]
					mRow := mag64[srcRow : srcRow+bw]
					lRow := lowest[srcRow : srcRow+bw]
					dstRow := buf[srcRow : srcRow+bw]
					for x, flag := range fRow {
						if flag&blockSignificant == 0 {
							continue
						}
						v := mRow[x]
						if v == 0 {
							continue
						}
						if low := lRow[x]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int32(v)
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x] = val
						nonZero = true
					}
				}
			}
		}
		if !nonZero {
			releaseInt32Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.int32s = buf
		entry.bytes = uint64(cap(buf)) * 4
	case int64:
		buf := acquireInt64Slice(n, true)
		nonZero := false
		if decoded.use32 {
			mag32 := decoded.mag32
			for word := range rowWords {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					y := word<<6 + bit
					if y >= bh {
						break
					}
					srcRow := y * bw
					fRow := flags[srcRow : srcRow+bw]
					mRow := mag32[srcRow : srcRow+bw]
					lRow := lowest[srcRow : srcRow+bw]
					dstRow := buf[srcRow : srcRow+bw]
					for x, flag := range fRow {
						if flag&blockSignificant == 0 {
							continue
						}
						v := uint64(mRow[x])
						if v == 0 {
							continue
						}
						if low := lRow[x]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int64(v)
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x] = val
						nonZero = true
					}
				}
			}
		} else {
			mag64 := decoded.magnitude
			for word := range rowWords {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					y := word<<6 + bit
					if y >= bh {
						break
					}
					srcRow := y * bw
					fRow := flags[srcRow : srcRow+bw]
					mRow := mag64[srcRow : srcRow+bw]
					lRow := lowest[srcRow : srcRow+bw]
					dstRow := buf[srcRow : srcRow+bw]
					for x, flag := range fRow {
						if flag&blockSignificant == 0 {
							continue
						}
						v := mRow[x]
						if v == 0 {
							continue
						}
						if low := lRow[x]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int64(v)
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x] = val
						nonZero = true
					}
				}
			}
		}
		if !nonZero {
			releaseInt64Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.int64s = buf
		entry.bytes = uint64(cap(buf)) * 8
	default:
		buf := acquireFloat64Slice(n, true)
		nonZero := false
		if decoded.use32 {
			mag32 := decoded.mag32
			for word := range rowWords {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					y := word<<6 + bit
					if y >= bh {
						break
					}
					srcRow := y * bw
					fRow := flags[srcRow : srcRow+bw]
					mRow := mag32[srcRow : srcRow+bw]
					lRow := lowest[srcRow : srcRow+bw]
					dstRow := buf[srcRow : srcRow+bw]
					for x, flag := range fRow {
						if flag&blockSignificant == 0 {
							continue
						}
						v := mRow[x]
						if v == 0 {
							continue
						}
						val := (float64(v) + halfExpTable[lRow[x]]) * scale
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x] = val
						nonZero = true
					}
				}
			}
		} else {
			mag64 := decoded.magnitude
			for word := range rowWords {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					y := word<<6 + bit
					if y >= bh {
						break
					}
					srcRow := y * bw
					fRow := flags[srcRow : srcRow+bw]
					mRow := mag64[srcRow : srcRow+bw]
					lRow := lowest[srcRow : srcRow+bw]
					dstRow := buf[srcRow : srcRow+bw]
					for x, flag := range fRow {
						if flag&blockSignificant == 0 {
							continue
						}
						v := mRow[x]
						if v == 0 {
							continue
						}
						val := (float64(v) + halfExpTable[lRow[x]]) * scale
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x] = val
						nonZero = true
					}
				}
			}
		}
		if !nonZero {
			releaseFloat64Slice(buf)
			entry.allZero = true
			return entry
		}
		entry.floats = buf
		entry.bytes = uint64(cap(buf)) * 8
	}
	return entry
}

// copyCachedWindowBlock 将缓存的码块系数快照按交集写入窗口样本缓冲
// 入参: entry 码块快照, blockBounds 码块边界, intersection 交集区域, level 分辨率级, orientation 子带方向, window 重建窗口, data 目标窗口缓冲
func copyCachedWindowBlock[T waveletSample](entry *cachedBlock, blockBounds, intersection image.Rectangle, level int, orientation bandOrientation, window image.Rectangle, data []T) {
	if entry == nil || entry.allZero {
		return
	}
	bw := blockBounds.Dx()
	winW := window.Dx()
	xShift := intersection.Min.X - blockBounds.Min.X
	count := intersection.Dx()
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
			srcRow := src[(y-blockBounds.Min.Y)*bw+xShift : (y-blockBounds.Min.Y)*bw+xShift+count]
			dstRow := dst[(y*2+oy-window.Min.Y)*winW+dstBaseX:]
			_ = dstRow[(count-1)*2]
			for x, v := range srcRow {
				if v != 0 {
					dstRow[x*2] = v
				}
			}
		}
	case []int64:
		src := entry.int64s
		for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
			srcRow := src[(y-blockBounds.Min.Y)*bw+xShift : (y-blockBounds.Min.Y)*bw+xShift+count]
			dstRow := dst[(y*2+oy-window.Min.Y)*winW+dstBaseX:]
			_ = dstRow[(count-1)*2]
			for x, v := range srcRow {
				if v != 0 {
					dstRow[x*2] = v
				}
			}
		}
	case []float64:
		src := entry.floats
		for y := intersection.Min.Y; y < intersection.Max.Y; y++ {
			srcRow := src[(y-blockBounds.Min.Y)*bw+xShift : (y-blockBounds.Min.Y)*bw+xShift+count]
			dstRow := dst[(y*2+oy-window.Min.Y)*winW+dstBaseX:]
			_ = dstRow[(count-1)*2]
			for x, v := range srcRow {
				if v != 0 {
					dstRow[x*2] = v
				}
			}
		}
	}
}

// storeWindowBlockCoefficients 按行位图与显著位跳过零系数，将交集码块系数写回窗口样本缓冲
// 入参: decoded 已解码码块, blockBounds 码块边界, intersection 交集区域, level 分辨率级, orientation 子带方向, window 重建窗口, reversible 是否可逆变换, scale 量化步长, data 目标窗口缓冲
func storeWindowBlockCoefficients[T waveletSample](decoded *codeBlock, blockBounds, intersection image.Rectangle, level int, orientation bandOrientation, window image.Rectangle, reversible bool, scale float64, data []T) {
	if !decoded.hasSig {
		return
	}
	bw := blockBounds.Dx()
	winW := window.Dx()
	xShift := intersection.Min.X - blockBounds.Min.X
	count := intersection.Dx()
	if count == 0 {
		return
	}
	yStart := intersection.Min.Y - blockBounds.Min.Y
	yEnd := intersection.Max.Y - blockBounds.Min.Y
	flags, lowest := decoded.flags, decoded.lowest
	ox := int(orientation & 1)
	oy := int(orientation >> 1)
	step := 1
	dstBaseX := intersection.Min.X - window.Min.X
	if level > 0 {
		step = 2
		dstBaseX = intersection.Min.X*2 + ox - window.Min.X
	}
	firstWord, lastWord := yStart>>6, (yEnd-1)>>6
	if reversible {
		if decoded.use32 {
			mag32 := decoded.mag32
			for word := firstWord; word <= lastWord; word++ {
				mask := decoded.rowSig[word]
				for mask != 0 {
					bit := bits.TrailingZeros64(mask)
					mask &= mask - 1
					by := word<<6 + bit
					if by < yStart {
						continue
					}
					if by >= yEnd {
						break
					}
					y := blockBounds.Min.Y + by
					srcRow := by*bw + xShift
					fRow := flags[srcRow : srcRow+count]
					mRow := mag32[srcRow : srcRow+count]
					lRow := lowest[srcRow : srcRow+count]
					ty := y
					if level > 0 {
						ty = y*2 + oy
					}
					dstRow := data[(ty-window.Min.Y)*winW+dstBaseX:]
					_ = fRow[count-1]
					_ = mRow[count-1]
					_ = lRow[count-1]
					_ = dstRow[(count-1)*step]
					x := 0
					for ; x+8 <= count; x += 8 {
						sig := binary.LittleEndian.Uint64(fRow[x:]) & blockSigMask64
						for sig != 0 {
							k := x + (bits.TrailingZeros64(sig) >> 3)
							sig &= sig - 1
							v := mRow[k]
							if v == 0 {
								continue
							}
							if low := lRow[k]; low > 0 {
								v |= uint32(1) << (low - 1)
							}
							val := int64(v)
							if fRow[k]&blockNegative != 0 {
								val = -val
							}
							dstRow[k*step] = T(val)
						}
					}
					for ; x < count; x++ {
						flag := fRow[x]
						if flag&blockSignificant == 0 {
							continue
						}
						v := mRow[x]
						if v == 0 {
							continue
						}
						if low := lRow[x]; low > 0 {
							v |= uint32(1) << (low - 1)
						}
						val := int64(v)
						if flag&blockNegative != 0 {
							val = -val
						}
						dstRow[x*step] = T(val)
					}
				}
			}
			return
		}
		mag64 := decoded.magnitude
		for word := firstWord; word <= lastWord; word++ {
			mask := decoded.rowSig[word]
			for mask != 0 {
				bit := bits.TrailingZeros64(mask)
				mask &= mask - 1
				by := word<<6 + bit
				if by < yStart {
					continue
				}
				if by >= yEnd {
					break
				}
				y := blockBounds.Min.Y + by
				srcRow := by*bw + xShift
				fRow := flags[srcRow : srcRow+count]
				mRow := mag64[srcRow : srcRow+count]
				lRow := lowest[srcRow : srcRow+count]
				ty := y
				if level > 0 {
					ty = y*2 + oy
				}
				dstRow := data[(ty-window.Min.Y)*winW+dstBaseX:]
				_ = fRow[count-1]
				_ = mRow[count-1]
				_ = lRow[count-1]
				_ = dstRow[(count-1)*step]
				for x, flag := range fRow {
					if flag&blockSignificant == 0 {
						continue
					}
					v := mRow[x]
					if v == 0 {
						continue
					}
					if low := lRow[x]; low > 0 {
						v |= uint64(1) << (low - 1)
					}
					val := int64(v)
					if flag&blockNegative != 0 {
						val = -val
					}
					dstRow[x*step] = T(val)
				}
			}
		}
		return
	}
	if decoded.use32 {
		mag32 := decoded.mag32
		for word := firstWord; word <= lastWord; word++ {
			mask := decoded.rowSig[word]
			for mask != 0 {
				bit := bits.TrailingZeros64(mask)
				mask &= mask - 1
				by := word<<6 + bit
				if by < yStart {
					continue
				}
				if by >= yEnd {
					break
				}
				y := blockBounds.Min.Y + by
				srcRow := by*bw + xShift
				fRow := flags[srcRow : srcRow+count]
				mRow := mag32[srcRow : srcRow+count]
				lRow := lowest[srcRow : srcRow+count]
				ty := y
				if level > 0 {
					ty = y*2 + oy
				}
				dstRow := data[(ty-window.Min.Y)*winW+dstBaseX:]
				_ = fRow[count-1]
				_ = mRow[count-1]
				_ = lRow[count-1]
				_ = dstRow[(count-1)*step]
				x := 0
				for ; x+8 <= count; x += 8 {
					sig := binary.LittleEndian.Uint64(fRow[x:]) & blockSigMask64
					for sig != 0 {
						k := x + (bits.TrailingZeros64(sig) >> 3)
						sig &= sig - 1
						v := mRow[k]
						if v == 0 {
							continue
						}
						val := (float64(v) + halfExpTable[lRow[k]]) * scale
						if fRow[k]&blockNegative != 0 {
							val = -val
						}
						dstRow[k*step] = T(val)
					}
				}
				for ; x < count; x++ {
					flag := fRow[x]
					if flag&blockSignificant == 0 {
						continue
					}
					v := mRow[x]
					if v == 0 {
						continue
					}
					val := (float64(v) + halfExpTable[lRow[x]]) * scale
					if flag&blockNegative != 0 {
						val = -val
					}
					dstRow[x*step] = T(val)
				}
			}
		}
		return
	}
	mag64 := decoded.magnitude
	for word := firstWord; word <= lastWord; word++ {
		mask := decoded.rowSig[word]
		for mask != 0 {
			bit := bits.TrailingZeros64(mask)
			mask &= mask - 1
			by := word<<6 + bit
			if by < yStart {
				continue
			}
			if by >= yEnd {
				break
			}
			y := blockBounds.Min.Y + by
			srcRow := by*bw + xShift
			fRow := flags[srcRow : srcRow+count]
			mRow := mag64[srcRow : srcRow+count]
			lRow := lowest[srcRow : srcRow+count]
			ty := y
			if level > 0 {
				ty = y*2 + oy
			}
			dstRow := data[(ty-window.Min.Y)*winW+dstBaseX:]
			_ = fRow[count-1]
			_ = mRow[count-1]
			_ = lRow[count-1]
			_ = dstRow[(count-1)*step]
			for x, flag := range fRow {
				if flag&blockSignificant == 0 {
					continue
				}
				v := mRow[x]
				if v == 0 {
					continue
				}
				val := (float64(v) + halfExpTable[lRow[x]]) * scale
				if flag&blockNegative != 0 {
					val = -val
				}
				dstRow[x*step] = T(val)
			}
		}
	}
}

// inverseWindow53 使用多核工作池与8列转置分块对交错系数执行单级二维5/3逆变换
// 入参: ctx Context, pool 持久化工作池, data 交错样本, window 窗口, workBuf 复用工作缓冲, perWorker 单Goroutine缓冲长度, strip 分块列数, workers 并发数
// 返回: error 错误信息
func inverseWindow53[T int32 | int64](ctx context.Context, pool *waveletPool, data []T, window image.Rectangle, workBuf []T, perWorker, strip, workers int) error {
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		active := min(workers, max(1, h/4))
		if err := pool.dispatch(ctx, active, h, func(wctx context.Context, id, start, end int) error {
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
			wavelet53Inverse(data[x:x+1], originY)
		}
		return ctx.Err()
	}
	colStrip := min(strip, w)
	colStride := h
	if colStrip > 1 {
		colStride = h | 1
	}
	blocks := (w + colStrip - 1) / colStrip
	return pool.dispatch(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+colStrip*colStride]
		cs := colStride
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * colStrip
			cols := min(colStrip, w-x0)
			if cols == 8 {
				c1, c2, c3, c4, c5, c6, c7 := cs, 2*cs, 3*cs, 4*cs, 5*cs, 6*cs, 7*cs
				_ = block[c7+h-1]
				for y := range h {
					row := data[y*w+x0 : y*w+x0+8]
					_ = row[7]
					block[y], block[c1+y], block[c2+y], block[c3+y] = row[0], row[1], row[2], row[3]
					block[c4+y], block[c5+y], block[c6+y], block[c7+y] = row[4], row[5], row[6], row[7]
				}
				for c := range 8 {
					wavelet53Inverse(block[c*cs:c*cs+h], originY)
				}
				for y := range h {
					row := data[y*w+x0 : y*w+x0+8]
					_ = row[7]
					row[0], row[1], row[2], row[3] = block[y], block[c1+y], block[c2+y], block[c3+y]
					row[4], row[5], row[6], row[7] = block[c4+y], block[c5+y], block[c6+y], block[c7+y]
				}
				continue
			}
			for y := range h {
				row := data[y*w+x0 : y*w+x0+cols]
				for c := range cols {
					block[c*cs+y] = row[c]
				}
			}
			for c := range cols {
				wavelet53Inverse(block[c*cs:c*cs+h], originY)
			}
			for y := range h {
				row := data[y*w+x0 : y*w+x0+cols]
				for c := range cols {
					row[c] = block[c*cs+y]
				}
			}
		}
		return wctx.Err()
	})
}

// inverseWindow97 使用多核工作池与8列转置分块对交错系数执行单级二维9/7逆变换
// 入参: ctx Context, pool 持久化工作池, data 交错样本, window 窗口, workBuf 复用工作缓冲, perWorker 单Goroutine缓冲长度, strip 分块列数, workers 并发数
// 返回: error 错误信息
func inverseWindow97(ctx context.Context, pool *waveletPool, data []float64, window image.Rectangle, workBuf []float64, perWorker, strip, workers int) error {
	w, h := window.Dx(), window.Dy()
	originX, originY := window.Min.X, window.Min.Y
	if w > 1 || originX&1 != 0 {
		active := min(workers, max(1, h/4))
		if err := pool.dispatch(ctx, active, h, func(wctx context.Context, id, start, end int) error {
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
	colStrip := min(strip, w)
	colStride := h
	if colStrip > 1 {
		colStride = h | 1
	}
	blocks := (w + colStrip - 1) / colStrip
	even := originY & 1
	return pool.dispatch(ctx, min(workers, blocks), blocks, func(wctx context.Context, id, start, end int) error {
		block := workBuf[id*perWorker : id*perWorker+colStrip*colStride]
		cs := colStride
		for blk := start; blk < end; blk++ {
			if err := wctx.Err(); err != nil {
				return err
			}
			x0 := blk * colStrip
			cols := min(colStrip, w-x0)
			if cols == 8 {
				c1, c2, c3, c4, c5, c6, c7 := cs, 2*cs, 3*cs, 4*cs, 5*cs, 6*cs, 7*cs
				_ = block[c7+h-1]
				for y := range h {
					scale := liftScale
					if (y&1)^even != 0 {
						scale = invLiftScale
					}
					row := data[y*w+x0 : y*w+x0+8]
					_ = row[7]
					block[y], block[c1+y], block[c2+y], block[c3+y] = row[0]*scale, row[1]*scale, row[2]*scale, row[3]*scale
					block[c4+y], block[c5+y], block[c6+y], block[c7+y] = row[4]*scale, row[5]*scale, row[6]*scale, row[7]*scale
				}
				for c := range 8 {
					col := block[c*cs : c*cs+h]
					lift97PairInto(col, col, even, -liftDelta, -liftGamma)
					lift97PairInto(col, col, even, -liftBeta, -liftAlpha)
				}
				for y := range h {
					row := data[y*w+x0 : y*w+x0+8]
					_ = row[7]
					row[0], row[1], row[2], row[3] = block[y], block[c1+y], block[c2+y], block[c3+y]
					row[4], row[5], row[6], row[7] = block[c4+y], block[c5+y], block[c6+y], block[c7+y]
				}
				continue
			}
			for y := range h {
				scale := liftScale
				if (y&1)^even != 0 {
					scale = invLiftScale
				}
				row := data[y*w+x0 : y*w+x0+cols]
				for c := range cols {
					block[c*cs+y] = row[c] * scale
				}
			}
			for c := range cols {
				col := block[c*cs : c*cs+h]
				lift97PairInto(col, col, even, -liftDelta, -liftGamma)
				lift97PairInto(col, col, even, -liftBeta, -liftAlpha)
			}
			for y := range h {
				row := data[y*w+x0 : y*w+x0+cols]
				for c := range cols {
					row[c] = block[c*cs+y]
				}
			}
		}
		return wctx.Err()
	})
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
	offset := ((y-s.Min.Y)*s.Dx() + x - s.Min.X) * c.width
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
