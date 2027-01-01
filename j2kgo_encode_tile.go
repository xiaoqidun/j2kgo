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
	"cmp"
	"context"
	"encoding/binary"
	"fmt"
	"image"
	"io"
	"math"
	"math/bits"
	"slices"
	"sync"
)

// packetLengthPayload PLT标记段中长度列表的最大字节数
const packetLengthPayload = 65532

// packedHeaderPayload PPT标记段可容纳的最大包头字节数
const packedHeaderPayload = 65532

// blockRateData 保存单个码块的下凸包截断点与预计算段斜率
type blockRateData struct {
	points []ratePoint
	slopes []float64
}

// tileEncoding 保存单个瓦片的分区、平坦码块编码结果及率失真分配状态
type tileEncoding struct {
	layouts        []componentLayout
	blockCount     int
	encoded        []encodedBlock
	layerPts       []ratePoint
	layerCount     int
	rates          []blockRateData
	prefixes       [][]ratePoint
	zeroPlanesInit bool
	budget         layoutBudget
}

// encodeBlockArena 按瓦片批量切分码块码字、码段与率失真点切片，消除逐码块堆分配
type encodeBlockArena struct {
	mu          sync.Mutex
	dataSlab    []byte
	dataPos     int
	dataChunk   int
	segSlab     []blockSegment
	segPos      int
	segChunk    int
	ptSlab      []ratePoint
	ptPos       int
	ptChunk     int
	budgetLimit uint64
	budgetBase  uint64
	outputLimit uint64
	used        uint64
}

// encodedBlockResult 保存并行编码后的单个码块结果及截断点
type encodedBlockResult struct {
	index    int
	encoded  encodedBlock
	points   []ratePoint
	prefixes []ratePoint
}

// encodeBlockTask 保存单个待编码码块的平坦任务参数
type encodeBlockTask struct {
	block            *packetBlock
	bandBounds       image.Rectangle
	xOffset          int
	yOffset          int
	orientation      bandOrientation
	comp             uint8
	maxPlanes        int
	scale            float64
	distortionWeight float64
	limit            int64
	memory           uint64
}

// encodingParameters 保存整幅图像或单个瓦片使用的编码参数
type encodingParameters struct {
	coding         codingStyle
	quant          *quantization
	components     map[int]componentEncoding
	progression    Progression
	volumes        []progressionVolume
	layerCount     int
	layers         []Layer
	roi            []image.Rectangle
	partPackets    int
	parameterBytes uint64
	mct            bool
	sop, eph       bool
	plt, ppt       bool
}

// packetLengthEncoding 记录PLT标记段的长度和可选编码数据
type packetLengthEncoding struct {
	length  uint64
	payload int
	markers int
	data    []byte
}

// packedHeaderEncoding 记录集中包头的分段信息及编码数据
type packedHeaderEncoding struct {
	length  uint64
	payload int
	markers int
	data    []byte
}

// newEncodeBlockArena 创建受瓦片内存预算约束的码块输出Arena
// 入参: blockCount 码块总数, needRates 是否需要率失真点, budgetLimit 总内存上限, budgetBase 已占用基线
// 返回: *encodeBlockArena 瓦片输出Arena
func newEncodeBlockArena(blockCount int, needRates bool, budgetLimit, budgetBase uint64) *encodeBlockArena {
	outputLimit := budgetLimit - budgetBase
	dataChunk := min(max(8192, blockCount*256), 65536)
	segChunk := max(16, blockCount)
	ptChunk := 0
	if needRates {
		ptChunk = min(max(256, blockCount*8), 8192)
	}
	return &encodeBlockArena{
		dataChunk:   dataChunk,
		segChunk:    segChunk,
		ptChunk:     ptChunk,
		budgetLimit: budgetLimit,
		budgetBase:  budgetBase,
		outputLimit: outputLimit,
	}
}

// buildTileEncoding 执行单瓦片样本加载、色彩与小波变换、码块并行编码及PCRD-opt分层
// 入参: ctx Context, raster 原始图像, plan 编码参数, index 瓦片序号, workers 瓦片内并发上限, pool 可复用小波工作池
// 返回: *tileEncoding 瓦片编码状态, error 错误信息
func buildTileEncoding(ctx context.Context, raster *Raster, plan encodingPlan, index, workers int, pool *waveletPool) (*tileEncoding, error) {
	tile := &tileEncoding{budget: layoutBudget{limit: plan.limits.MaxMemoryBytes}}
	if err := tile.budget.add(uint64(len(plan.info.Components)), 256); err != nil {
		return nil, err
	}
	tile.layouts = make([]componentLayout, len(plan.info.Components))
	totalBlocks := 0
	for c, info := range plan.info.Components {
		var err error
		tile.layouts[c], err = makeComponentLayout(ctx, plan.tileBounds(index), info, plan.componentCoding(c), plan.componentQuantization(c), &tile.budget)
		if err != nil {
			return nil, err
		}
		for r := range tile.layouts[c].resolutions {
			for p := range tile.layouts[c].resolutions[r].precincts {
				for b := range tile.layouts[c].resolutions[r].precincts[p].bands {
					band := &tile.layouts[c].resolutions[r].precincts[p].bands[b]
					for k := range band.blocks {
						band.blocks[k].encodeIndex = int32(totalBlocks)
						totalBlocks++
					}
				}
			}
		}
	}
	tile.blockCount = totalBlocks
	if err := tile.budget.add(uint64(totalBlocks), 32); err != nil {
		return nil, err
	}
	tile.encoded = make([]encodedBlock, totalBlocks)
	needRates := (len(plan.layers) > 0 && plan.layers[0].BitsPerPixel > 0) || (len(plan.roi) > 0 && plan.layerCount > 1)
	if needRates {
		if err := tile.budget.add(uint64(totalBlocks), 48); err != nil {
			return nil, err
		}
		tile.rates = make([]blockRateData, totalBlocks)
	}
	for first := 0; first < len(tile.layouts); {
		count := 1
		if first == 0 && plan.mct {
			count = 3
		}
		var planes [3]tileSamples
		releasePlanes := func() {
			for c := range count {
				planes[c].release()
			}
		}
		var reserved uint64
		reversible := tile.layouts[first].coding.reversible
		useInt32 := reversible
		if useInt32 {
			for c := range count {
				if plan.info.Components[first+c].Precision > 16 || tile.layouts[first+c].coding.levels > 9 {
					useInt32 = false
					break
				}
			}
		}
		elemBytes := uint64(8)
		if useInt32 {
			elemBytes = 4
		}
		var offsets [3]int64
		var heights [3]int
		totalRows := 0
		totalSamples := 0
		for c := range count {
			component := &raster.components[first+c]
			bounds := tile.layouts[first+c].bounds
			n, err := checkedProduct("tile samples", uint64(bounds.Dx()), uint64(bounds.Dy()), min(plan.limits.MaxSamples, uint64(^uint(0)>>1)/elemBytes))
			if err != nil {
				releasePlanes()
				return nil, err
			}
			if err := tile.budget.add(n, elemBytes); err != nil {
				releasePlanes()
				return nil, err
			}
			reserved += n * elemBytes
			planes[c].bounds = bounds
			planes[c].pooled = true
			if reversible {
				if useInt32 {
					planes[c].int32s = acquireInt32Slice(int(n), false)
				} else {
					planes[c].integers = acquireInt64Slice(int(n), false)
				}
			} else {
				planes[c].floats = acquireFloat64Slice(int(n), false)
			}
			if bounds.Dy() > 0 && (bounds.Min.Y < component.bounds.Min.Y || bounds.Max.Y > component.bounds.Max.Y || bounds.Min.X < component.bounds.Min.X || bounds.Max.X > component.bounds.Max.X) {
				releasePlanes()
				return nil, fmt.Errorf("sample span out of bounds")
			}
			if !component.info.Signed {
				offsets[c] = int64(1) << (component.info.Precision - 1)
			}
			heights[c] = bounds.Dy()
			totalRows += heights[c]
			totalSamples += int(n)
		}
		if totalRows > 0 {
			avgWidth := max(1, totalSamples/totalRows)
			minRows := max(16, (colorParallelSamples/2)/avgWidth)
			if resolveWorkers(workers) > 1 && totalRows >= minRows*2 {
				if err := loadTilePlanesParallel(ctx, pool, workers, totalRows, minRows, raster, first, count, planes, offsets, heights, reversible, useInt32); err != nil {
					releasePlanes()
					return nil, err
				}
			} else if err := loadTilePlaneRows(ctx, raster, first, count, planes[:count], offsets[:count], heights[:count], reversible, useInt32, 0, totalRows); err != nil {
				releasePlanes()
				return nil, err
			}
		}
		if count == 3 {
			if err := applyColorTransformWithPool(ctx, pool, planes, reversible, false, workers); err != nil {
				releasePlanes()
				return nil, err
			}
		}
		if err := tile.components(ctx, first, count, planes[:count], plan, workers, pool); err != nil {
			releasePlanes()
			return nil, err
		}
		releasePlanes()
		tile.budget.used -= reserved
		first += count
	}
	if err := tile.allocateLayers(ctx, plan, index); err != nil {
		return nil, err
	}
	return tile, nil
}

// loadTilePlanesParallel 复用持久化工作池按行带并发加载瓦片各分量样本
// 入参: ctx Context, pool 持久化工作池, workers 并发上限, totalRows 合并总行数, minRows 单核最小行数, raster 原始图像, first 起始分量索引, count 本组分量数, planes 目标样本平面, offsets 各分量直流偏移, heights 各分量行数, reversible 是否可逆, useInt32 是否使用int32存储
// 返回: error 错误信息
func loadTilePlanesParallel(ctx context.Context, pool *waveletPool, workers, totalRows, minRows int, raster *Raster, first, count int, planes [3]tileSamples, offsets [3]int64, heights [3]int, reversible, useInt32 bool) error {
	return runStripeWorkersWithPool(ctx, pool, workers, totalRows, minRows, true, func(wctx context.Context, start, end int) error {
		return loadTilePlaneRows(wctx, raster, first, count, planes[:count], offsets[:count], heights[:count], reversible, useInt32, start, end)
	})
}

// loadTilePlaneRows 按行区间将原始分量样本加载并施加直流偏移到瓦片平面切片
// 入参: ctx Context, raster 原始图像, first 起始分量索引, count 本组分量数, planes 目标样本平面, offsets 各分量直流偏移, heights 各分量行数, reversible 是否可逆, useInt32 是否使用int32存储, start 起始合并行号, end 结束合并行号
// 返回: error 错误信息
func loadTilePlaneRows(ctx context.Context, raster *Raster, first, count int, planes []tileSamples, offsets []int64, heights []int, reversible, useInt32 bool, start, end int) error {
	c := 0
	dy := start
	for c < count && dy >= heights[c] {
		dy -= heights[c]
		c++
	}
	for rem := end - start; rem > 0; {
		take := min(rem, heights[c]-dy)
		component := &raster.components[first+c]
		bounds := planes[c].bounds
		w := bounds.Dx()
		off := offsets[c]
		for k := range take {
			if k&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			row := dy + k
			y := bounds.Min.Y + row
			rowStart := row * w
			if useInt32 {
				if err := component.readRowInt32(planes[c].int32s[rowStart:rowStart+w], bounds.Min.X, y, int32(off)); err != nil {
					return err
				}
			} else if reversible {
				if err := component.readRowInt64(planes[c].integers[rowStart:rowStart+w], bounds.Min.X, y, off); err != nil {
					return err
				}
			} else {
				if err := component.readRowFloat64(planes[c].floats[rowStart:rowStart+w], bounds.Min.X, y, off); err != nil {
					return err
				}
			}
		}
		rem -= take
		c++
		dy = 0
	}
	return ctx.Err()
}

// loadEncodeBlock 将子带样本量化并按条带列优先幅度与32位列打包符号位写入复用码块缓冲，同时计算有效位平面数和初始失真
// 入参: b 复用码块缓冲, samples 瓦片样本, mask ROI掩码, stride 样本行跨度, bandBounds 子带边界, blockBounds 码块边界, xOffset 子带水平偏移, yOffset 子带垂直偏移, reversible 是否可逆变换, scale 量化步长, limit 动态范围上限, shift ROI移位量, needRates 是否累计初始失真
// 返回: int 有效位平面数, float64 背景初始失真, float64 ROI未缩放初始失真, error 错误信息
func loadEncodeBlock(b *codeBlock, samples tileSamples, mask []bool, stride int, bandBounds, blockBounds image.Rectangle, xOffset, yOffset int, reversible bool, scale float64, limit int64, shift uint8, needRates bool) (int, float64, float64, error) {
	b.roi = shift
	bw, bh := blockBounds.Dx(), blockBounds.Dy()
	colStride := b.colStride
	stripes := (bh + 3) >> 2
	planes := 0
	var initBase, initROI float64
	wroteNeg := false
	if b.use32 && mask == nil && shift == 0 {
		mag32 := b.mag32
		colStates := b.colStates
		clear(b.stripeOr32[:stripes])
		var orMag uint32
		if reversible {
			if samples.int32s != nil {
				int32s := samples.int32s
				limit32 := int32(min(limit, math.MaxInt32))
				baseX := blockBounds.Min.X - bandBounds.Min.X + xOffset
				baseY := blockBounds.Min.Y - bandBounds.Min.Y + yOffset
				for sIdx := range stripes {
					by0 := sIdx << 2
					rows := min(4, bh-by0)
					mStripe := mag32[sIdx*(bw<<2) : (sIdx+1)*(bw<<2)]
					sCols := colStates[sIdx*colStride+1 : sIdx*colStride+1+bw]
					var stripeOr uint32
					if rows == 4 && !needRates {
						off0 := (baseY+by0)*stride + baseX
						r0 := int32s[off0 : off0+bw]
						r1 := int32s[off0+stride : off0+stride+bw]
						r2 := int32s[off0+stride*2 : off0+stride*2+bw]
						r3 := int32s[off0+stride*3 : off0+stride*3+bw]
						_ = r3[bw-1]
						_ = sCols[bw-1]
						_ = mStripe[(bw<<2)-1]
						for x := range bw {
							v0, v1, v2, v3 := r0[x], r1[x], r2[x], r3[x]
							if v0 <= -limit32 || v0 >= limit32 || v1 <= -limit32 || v1 >= limit32 || v2 <= -limit32 || v2 >= limit32 || v3 <= -limit32 || v3 >= limit32 {
								return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
							}
							var negMask uint32
							if v0 < 0 {
								negMask |= 1 << 9
								v0 = -v0
							}
							if v1 < 0 {
								negMask |= 1 << 10
								v1 = -v1
							}
							if v2 < 0 {
								negMask |= 1 << 11
								v2 = -v2
							}
							if v3 < 0 {
								negMask |= 1 << 12
								v3 = -v3
							}
							if negMask != 0 {
								sCols[x] = negMask
								wroteNeg = true
							}
							m0, m1, m2, m3 := uint32(v0), uint32(v1), uint32(v2), uint32(v3)
							mCol := x << 2
							mStripe[mCol] = m0
							mStripe[mCol+1] = m1
							mStripe[mCol+2] = m2
							mStripe[mCol+3] = m3
							stripeOr |= m0 | m1 | m2 | m3
						}
					} else {
						for r := range rows {
							srcOff := (baseY+by0+r)*stride + baseX
							srcRow := int32s[srcOff : srcOff+bw]
							negBit := uint32(1) << (uint(r) + 9)
							var rowOr uint32
							if needRates {
								for x, value := range srcRow {
									if value <= -limit32 || value >= limit32 {
										return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
									}
									if value < 0 {
										sCols[x] |= negBit
										wroteNeg = true
										value = -value
									}
									mag := uint32(value)
									mStripe[(x<<2)+r] = mag
									rowOr |= mag
									if mag != 0 {
										d := float64(mag)
										initBase += d * d
									}
								}
							} else {
								for x, value := range srcRow {
									if value <= -limit32 || value >= limit32 {
										return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
									}
									if value < 0 {
										sCols[x] |= negBit
										wroteNeg = true
										value = -value
									}
									mag := uint32(value)
									mStripe[(x<<2)+r] = mag
									rowOr |= mag
								}
							}
							stripeOr |= rowOr
						}
					}
					b.stripeOr32[sIdx&255] = stripeOr
					orMag |= stripeOr
				}
				if wroteNeg {
					b.colAllDirty = true
					b.colDirtyStripes = stripes
				}
				b.stripeOr32Valid = true
				return bits.Len32(orMag), initBase, 0, nil
			}
			integers := samples.integers
			for y := blockBounds.Min.Y; y < blockBounds.Max.Y; y++ {
				by := y - blockBounds.Min.Y
				sIdx := by >> 2
				r := by & 3
				negBit := uint32(1) << (uint(r) + 9)
				srcOff := (y-bandBounds.Min.Y+yOffset)*stride + blockBounds.Min.X - bandBounds.Min.X + xOffset
				srcRow := integers[srcOff : srcOff+bw]
				mStripe := mag32[sIdx*(bw<<2) : (sIdx+1)*(bw<<2)]
				sCols := colStates[sIdx*colStride+1 : sIdx*colStride+1+bw]
				var rowOr uint32
				for x, value := range srcRow {
					if value <= -limit || value >= limit {
						return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
					}
					if value < 0 {
						sCols[x] |= negBit
						wroteNeg = true
						value = -value
					}
					mag := uint32(value)
					mStripe[(x<<2)+r] = mag
					rowOr |= mag
					if needRates && mag != 0 {
						d := float64(mag)
						initBase += d * d
					}
				}
				b.stripeOr32[sIdx&255] |= rowOr
				orMag |= rowOr
			}
			if wroteNeg {
				b.colAllDirty = true
				b.colDirtyStripes = stripes
			}
			b.stripeOr32Valid = true
			return bits.Len32(orMag), initBase, 0, nil
		}
		floats := samples.floats
		invScale := 1.0 / scale
		fastInv := scale > 0 && invScale > 0 && !math.IsInf(invScale, 0) && invScale*scale >= 0.999999 && invScale*scale <= 1.000001
		limitF := float64(limit)
		deadZone := scale * (1.0 - 1e-5)
		if fastInv {
			for y := blockBounds.Min.Y; y < blockBounds.Max.Y; y++ {
				by := y - blockBounds.Min.Y
				sIdx := by >> 2
				r := by & 3
				negBit := uint32(1) << (uint(r) + 9)
				srcOff := (y-bandBounds.Min.Y+yOffset)*stride + blockBounds.Min.X - bandBounds.Min.X + xOffset
				srcRow := floats[srcOff : srcOff+bw]
				mStripe := mag32[sIdx*(bw<<2) : (sIdx+1)*(bw<<2)]
				sCols := colStates[sIdx*colStride+1 : sIdx*colStride+1+bw]
				var rowOr uint32
				for x, sv := range srcRow {
					absSV := math.Abs(sv)
					if absSV < deadZone {
						mStripe[(x<<2)+r] = 0
						continue
					}
					av := absSV * invScale
					if !(av < limitF) {
						vExact := sv / scale
						if math.Float64bits(vExact)&float64ExpMask == float64ExpMask || math.Abs(vExact) >= 1<<62 {
							return 0, 0, 0, FormatError("quantized coefficient range")
						}
						value := int64(vExact)
						if value <= -limit || value >= limit {
							return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
						}
						if value < 0 {
							sCols[x] |= negBit
							wroteNeg = true
							value = -value
						}
						mag := uint32(value)
						mStripe[(x<<2)+r] = mag
						rowOr |= mag
						if needRates && mag != 0 {
							d := float64(mag)
							initBase += d * d
						}
						continue
					}
					mag := uint32(av)
					if mag == 0 || math.Abs((av-float64(mag))-0.5) >= 0.5-1e-5 {
						vExact := sv / scale
						if math.Float64bits(vExact)&float64ExpMask == float64ExpMask || math.Abs(vExact) >= 1<<62 {
							return 0, 0, 0, FormatError("quantized coefficient range")
						}
						value := int64(vExact)
						if value <= -limit || value >= limit {
							return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
						}
						if value < 0 {
							value = -value
						}
						mag = uint32(value)
						if mag == 0 {
							mStripe[(x<<2)+r] = 0
							continue
						}
					}
					if sv < 0 {
						sCols[x] |= negBit
						wroteNeg = true
					}
					mStripe[(x<<2)+r] = mag
					rowOr |= mag
					if needRates {
						d := float64(mag)
						initBase += d * d
					}
				}
				b.stripeOr32[sIdx&255] |= rowOr
				orMag |= rowOr
			}
			if wroteNeg {
				b.colAllDirty = true
				b.colDirtyStripes = stripes
			}
			b.stripeOr32Valid = true
			return bits.Len32(orMag), initBase, 0, nil
		}
		for y := blockBounds.Min.Y; y < blockBounds.Max.Y; y++ {
			by := y - blockBounds.Min.Y
			sIdx := by >> 2
			r := by & 3
			negBit := uint32(1) << (uint(r) + 9)
			srcOff := (y-bandBounds.Min.Y+yOffset)*stride + blockBounds.Min.X - bandBounds.Min.X + xOffset
			srcRow := floats[srcOff : srcOff+bw]
			mStripe := mag32[sIdx*(bw<<2) : (sIdx+1)*(bw<<2)]
			sCols := colStates[sIdx*colStride+1 : sIdx*colStride+1+bw]
			var rowOr uint32
			for x, sv := range srcRow {
				v := sv / scale
				if math.Float64bits(v)&float64ExpMask == float64ExpMask || math.Abs(v) >= 1<<62 {
					return 0, 0, 0, FormatError("quantized coefficient range")
				}
				value := int64(v)
				if value <= -limit || value >= limit {
					return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
				}
				if value < 0 {
					sCols[x] |= negBit
					wroteNeg = true
					value = -value
				}
				mag := uint32(value)
				mStripe[(x<<2)+r] = mag
				rowOr |= mag
				if needRates && mag != 0 {
					d := float64(mag)
					initBase += d * d
				}
			}
			b.stripeOr32[sIdx&255] |= rowOr
			orMag |= rowOr
		}
		if wroteNeg {
			b.colAllDirty = true
			b.colDirtyStripes = stripes
		}
		b.stripeOr32Valid = true
		return bits.Len32(orMag), initBase, 0, nil
	}
	for y := blockBounds.Min.Y; y < blockBounds.Max.Y; y++ {
		by := y - blockBounds.Min.Y
		sIdx := by >> 2
		r := by & 3
		negBit := uint32(1) << (uint(r) + 9)
		srcRow := (y-bandBounds.Min.Y+yOffset)*stride - bandBounds.Min.X + xOffset
		mStripe0 := sIdx * (bw << 2)
		sCols := b.colStates[sIdx*colStride+1 : sIdx*colStride+1+bw]
		for x := blockBounds.Min.X; x < blockBounds.Max.X; x++ {
			bx := x - blockBounds.Min.X
			source := srcRow + x
			mi := mStripe0 + (bx << 2) + r
			var value int64
			if reversible {
				if samples.int32s != nil {
					value = int64(samples.int32s[source])
				} else {
					value = samples.integers[source]
				}
			} else {
				v := samples.floats[source] / scale
				if math.Float64bits(v)&float64ExpMask == float64ExpMask || math.Abs(v) >= 1<<62 {
					return 0, 0, 0, FormatError("quantized coefficient range")
				}
				value = int64(v)
			}
			if value <= -limit || value >= limit {
				return 0, 0, 0, FormatError("coefficient exceeds JPEG2000 dynamic range")
			}
			if value == math.MinInt64 {
				return 0, 0, 0, UnsupportedError("code-block coefficient precision")
			}
			if value < 0 {
				sCols[bx] |= negBit
				wroteNeg = true
				value = -value
			}
			mag := uint64(value)
			if b.use32 {
				b.mag32[mi] = uint32(mag)
			} else {
				b.magnitude[mi] = mag
			}
			depth := bits.Len64(mag)
			if depth > 62 {
				return 0, 0, 0, UnsupportedError("code-block coefficient precision")
			}
			isROI := mask != nil && mask[source] && shift != 0
			if isROI {
				b.setROI(mi)
				if depth != 0 {
					depth += int(shift)
				}
			} else if shift != 0 && depth > int(shift) {
				return 0, 0, 0, FormatError("ROI shift below background precision")
			}
			if needRates && mag != 0 {
				d := float64(mag) * float64(mag)
				if isROI {
					initROI += d
				} else {
					initBase += d
				}
			}
			planes = max(planes, depth)
		}
	}
	if wroteNeg {
		b.colAllDirty = true
		b.colDirtyStripes = stripes
	}
	if planes > 292 {
		return 0, 0, 0, FormatError("ROI code-block precision")
	}
	return planes, initBase, initROI, nil
}

// initializeTagTree 设置标签树的叶节点值，并逐层计算父节点最小值
// 入参: tree 标签树, value 叶节点取值
func initializeTagTree(tree *tagTree, value func(int) uint32) {
	for i := range tree.nodes {
		node := &tree.nodes[i]
		node.value, node.low, node.known = math.MaxUint32, 0, false
		if i < tree.leaves {
			node.value = value(i)
		}
	}
	for i := range tree.nodes {
		node := &tree.nodes[i]
		if node.parent >= 0 {
			tree.nodes[node.parent].value = min(tree.nodes[node.parent].value, node.value)
		}
	}
}

// resetTagTreeState 仅重置标签树渐进查询状态，保留已建好的叶与父节点最小值
// 入参: tree 标签树
func resetTagTreeState(tree *tagTree) {
	for i := range tree.nodes {
		node := &tree.nodes[i]
		node.low, node.known = 0, false
	}
}

// encodeProgressions 写入POC参数，单字节分量索引的终点256以零表示
// 入参: volumes 渐进范围, count 分量总数
// 返回: []byte 标记参数
func encodeProgressions(volumes []progressionVolume, count int) []byte {
	width := 7
	if count >= 257 {
		width = 9
	}
	data := make([]byte, 0, len(volumes)*width)
	for _, volume := range volumes {
		data = append(data, byte(volume.resolutionStart))
		data = appendComponentIndex(data, volume.componentStart, count)
		data = binary.BigEndian.AppendUint16(data, uint16(volume.layerEnd))
		data = append(data, byte(volume.resolutionEnd))
		data = appendComponentIndex(data, volume.componentEnd, count)
		data = append(data, byte(volume.order))
	}
	return data
}

// emptyPacketLengthSize 计算空数据包对应的PLT总长度，每个包长占一个编码字节
// 入参: count 数据包数量
// 返回: uint64 PLT总字节数, error 错误信息
func emptyPacketLengthSize(count uint64) (uint64, error) {
	if count == 0 {
		return 0, nil
	}
	markers := (count-1)/packetLengthPayload + 1
	if markers > 256 {
		return 0, &LimitError{Resource: "encoded PLT markers", Limit: 256, Required: markers}
	}
	return count + markers*5, nil
}

// emptyPackedHeaderSize 计算空数据包对应的PPT总长度
// 入参: count 数据包数量, eph 是否包含EPH
// 返回: uint64 PPT总字节数, error 错误信息
func emptyPackedHeaderSize(count uint64, eph bool) (uint64, error) {
	if count == 0 {
		return 0, nil
	}
	size := uint64(1)
	if eph {
		size += 2
	}
	markers := (count-1)/(packedHeaderPayload/size) + 1
	if markers > 256 {
		return 0, &LimitError{Resource: "encoded PPT markers", Limit: 256, Required: markers}
	}
	return count*size + markers*5, nil
}

// commit 校验内存预算并将单码块的码字、码段与率失真点单次切分至瓦片级Arena
// 入参: data 紧凑码字字节, segLens 各码段字节数, segPasses 各码段遍数, hullPts 压缩后率失真点, rawPref 全量前缀点
// 返回: []blockSegment 码段切片, []ratePoint 率失真点切片, []ratePoint 全量前缀切片, error 错误信息
func (a *encodeBlockArena) commit(data []byte, segLens, segPasses []int, hullPts, rawPref []ratePoint) ([]blockSegment, []ratePoint, []ratePoint, error) {
	nSeg := len(segLens)
	nData := len(data)
	nHull := len(hullPts)
	nPref := len(rawPref)
	delta, err := checkedProduct("layout memory", uint64(nSeg), 32, a.budgetLimit)
	if err != nil {
		return nil, nil, nil, err
	}
	delta, err = checkTotal("layout memory", delta, uint64(nData), a.budgetLimit)
	if err != nil {
		return nil, nil, nil, err
	}
	if nHull > 0 {
		ptBytes, err := checkedProduct("layout memory", uint64(nHull), 24, a.budgetLimit)
		if err != nil {
			return nil, nil, nil, err
		}
		delta, err = checkTotal("layout memory", delta, ptBytes, a.budgetLimit)
		if err != nil {
			return nil, nil, nil, err
		}
	}
	if nPref > 0 {
		pfBytes, err := checkedProduct("layout memory", uint64(nPref), 24, a.budgetLimit)
		if err != nil {
			return nil, nil, nil, err
		}
		delta, err = checkTotal("layout memory", delta, pfBytes, a.budgetLimit)
		if err != nil {
			return nil, nil, nil, err
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if delta > a.outputLimit || a.used > a.outputLimit-delta {
		return nil, nil, nil, &LimitError{Resource: "layout memory", Limit: a.budgetLimit, Required: a.budgetBase + a.used + delta}
	}
	rem := a.outputLimit - a.used
	var segs []blockSegment
	if nSeg > 0 {
		if len(a.segSlab)-a.segPos < nSeg {
			capN := int(min(uint64(max(nSeg, a.segChunk)), rem/32))
			a.segSlab = make([]blockSegment, max(nSeg, capN))
			a.segPos = 0
		}
		segs = a.segSlab[a.segPos : a.segPos+nSeg : a.segPos+nSeg]
		a.segPos += nSeg
	}
	var out []byte
	if nData > 0 {
		if nData > a.dataChunk/2 {
			out = make([]byte, nData)
		} else {
			if len(a.dataSlab)-a.dataPos < nData {
				capN := int(min(uint64(max(nData, a.dataChunk)), rem))
				a.dataSlab = make([]byte, max(nData, capN))
				a.dataPos = 0
				if a.dataChunk < 262144 {
					a.dataChunk = min(262144, a.dataChunk*2)
				}
			}
			out = a.dataSlab[a.dataPos : a.dataPos+nData : a.dataPos+nData]
			a.dataPos += nData
		}
		copy(out, data)
	}
	pos := 0
	for i := range nSeg {
		n := segLens[i]
		var segData []byte
		if n > 0 {
			segData = out[pos : pos+n : pos+n]
			pos += n
		}
		segs[i] = blockSegment{data: segData, passes: segPasses[i]}
	}
	allocPts := func(src []ratePoint) []ratePoint {
		n := len(src)
		if n == 0 {
			return nil
		}
		var dst []ratePoint
		if a.ptChunk == 0 || n > a.ptChunk/2 {
			dst = make([]ratePoint, n)
		} else {
			if len(a.ptSlab)-a.ptPos < n {
				capN := int(min(uint64(max(n, a.ptChunk)), rem/24))
				a.ptSlab = make([]ratePoint, max(n, capN))
				a.ptPos = 0
				if a.ptChunk < 16384 {
					a.ptChunk = min(16384, a.ptChunk*2)
				}
			}
			dst = a.ptSlab[a.ptPos : a.ptPos+n : a.ptPos+n]
			a.ptPos += n
		}
		copy(dst, src)
		return dst
	}
	outPts := allocPts(hullPts)
	outPref := allocPts(rawPref)
	a.used += delta
	return segs, outPts, outPref, nil
}

// tile 编码一个瓦片并直接写出各段码字
// 入参: raster 原始图像, plan 编码参数, index 瓦片序号, pool 可复用小波工作池
// 返回: error 错误信息
func (w *codestreamWriter) tile(raster *Raster, plan encodingPlan, index int, pool *waveletPool) error {
	tile, err := buildTileEncoding(w.ctx, raster, plan, index, plan.workers, pool)
	if err != nil {
		return err
	}
	return tile.write(w, plan, index)
}

// components 对同组瓦片分量合并执行多核小波正变换、量化和码块单池并行编码，减少跨分量同步栅栏
// 入参: ctx 上下文, first 起始分量索引, count 本组分量数（1或3）, samples 各分量样本切片, plan 编码参数, workers 并发上限, pool 可复用小波工作池
// 返回: error 错误信息
func (t *tileEncoding) components(ctx context.Context, first, count int, samples []tileSamples, plan encodingPlan, workers int, pool *waveletPool) error {
	var masks [3][]bool
	var maskMem uint64
	defer func() { t.budget.used -= maskMem }()
	for c := range count {
		layout := &t.layouts[first+c]
		if samples[c].bounds.Empty() {
			continue
		}
		mask, err := makeROIMask(ctx, layout, plan.info.Components[first+c], plan.roi, &t.budget)
		if err != nil {
			return err
		}
		masks[c] = mask
		maskMem += uint64(len(mask))
	}
	waveletWorkers := resolveWorkers(workers)
	homogeneous := count > 1 && !samples[0].bounds.Empty() && t.layouts[first].coding.levels > 0
	if homogeneous {
		l0 := &t.layouts[first]
		i32_0 := samples[0].int32s != nil
		for c := 1; c < count; c++ {
			lc := &t.layouts[first+c]
			if samples[c].bounds != samples[0].bounds || lc.coding.levels != l0.coding.levels || lc.coding.reversible != l0.coding.reversible || (samples[c].int32s != nil) != i32_0 {
				homogeneous = false
				break
			}
		}
	}
	if homogeneous {
		l0 := &t.layouts[first]
		elemBytes := uint64(8)
		if samples[0].int32s != nil {
			elemBytes = 4
		}
		minWavelet := uint64(max(samples[0].bounds.Dx(), samples[0].bounds.Dy())*2) * elemBytes
		if err := t.budget.add(1, minWavelet); err != nil {
			return err
		}
		waveletBudget := (t.budget.limit - t.budget.used) + minWavelet
		var err error
		if l0.coding.reversible {
			if samples[0].int32s != nil {
				var p32 [3][]int32
				for c := range count {
					p32[c] = samples[c].int32s
				}
				err = transformWavelet53ForwardMultiWithPool(ctx, pool, p32[:count], samples[0].bounds.Dx(), samples[0].bounds, l0.coding.levels, waveletBudget, waveletWorkers)
			} else {
				var p64 [3][]int64
				for c := range count {
					p64[c] = samples[c].integers
				}
				err = transformWavelet53ForwardMultiWithPool(ctx, pool, p64[:count], samples[0].bounds.Dx(), samples[0].bounds, l0.coding.levels, waveletBudget, waveletWorkers)
			}
		} else {
			var pf64 [3][]float64
			for c := range count {
				pf64[c] = samples[c].floats
			}
			err = transformWavelet97ForwardMultiWithPool(ctx, pool, pf64[:count], samples[0].bounds.Dx(), samples[0].bounds, l0.coding.levels, waveletBudget, waveletWorkers)
		}
		t.budget.used -= minWavelet
		if err != nil {
			return err
		}
	} else {
		for c := range count {
			layout := &t.layouts[first+c]
			if samples[c].bounds.Empty() {
				continue
			}
			elemBytes := uint64(8)
			if samples[c].int32s != nil {
				elemBytes = 4
			}
			minWavelet := uint64(max(samples[c].bounds.Dx(), samples[c].bounds.Dy())*2) * elemBytes
			if err := t.budget.add(1, minWavelet); err != nil {
				return err
			}
			waveletBudget := (t.budget.limit - t.budget.used) + minWavelet
			var err error
			if layout.coding.reversible {
				if samples[c].int32s != nil {
					err = transformWavelet53WithPool(ctx, pool, samples[c].int32s, samples[c].bounds.Dx(), samples[c].bounds, layout.coding.levels, false, waveletBudget, waveletWorkers)
				} else {
					err = transformWavelet53WithPool(ctx, pool, samples[c].integers, samples[c].bounds.Dx(), samples[c].bounds, layout.coding.levels, false, waveletBudget, waveletWorkers)
				}
			} else {
				err = transformWavelet97WithPool(ctx, pool, samples[c].floats, samples[c].bounds.Dx(), samples[c].bounds, layout.coding.levels, false, waveletBudget, waveletWorkers)
			}
			t.budget.used -= minWavelet
			if err != nil {
				return err
			}
		}
	}
	blockCount := 0
	for c := range count {
		layout := &t.layouts[first+c]
		if samples[c].bounds.Empty() {
			continue
		}
		quant := plan.componentQuantization(first + c)
		if masks[c] != nil {
			for _, step := range quant.steps {
				layout.roi = max(layout.roi, uint8(max(0, quant.guard+step.exponent-1)))
			}
		}
		for _, resolution := range layout.resolutions {
			for _, precinct := range resolution.precincts {
				for _, band := range precinct.bands {
					blockCount += len(band.blocks)
				}
			}
		}
	}
	if blockCount == 0 {
		return nil
	}
	if err := t.budget.add(uint64(blockCount), 88); err != nil {
		return err
	}
	resultsMem := uint64(blockCount) * 88
	defer func() { t.budget.used -= resultsMem }()
	var work decodeWork
	available := t.budget.limit - t.budget.used
	tasks := make([]encodeBlockTask, 0, blockCount)
	var strides [3]int
	var reversibles [3]bool
	var styles [3]CodeBlockStyle
	var rois [3]uint8
	for c := range count {
		layout := &t.layouts[first+c]
		if samples[c].bounds.Empty() {
			continue
		}
		strides[c] = layout.bounds.Dx()
		reversibles[c] = layout.coding.reversible
		styles[c] = layout.coding.style
		rois[c] = layout.roi
		info := plan.info.Components[first+c]
		quant := plan.componentQuantization(first + c)
		weight := plan.componentRateWeight(first + c)
		for level, resolution := range layout.resolutions {
			low := reduceBounds(layout.bounds, layout.coding.levels-level+1)
			for _, precinct := range resolution.precincts {
				for _, band := range precinct.bands {
					xOffset, yOffset, bandIndex := 0, 0, 0
					if band.orientation&1 != 0 {
						xOffset = low.Dx()
					}
					if band.orientation&2 != 0 {
						yOffset = low.Dy()
					}
					if level > 0 {
						bandIndex = 3*(level-1) + int(band.orientation)
					}
					step, err := quant.step(bandIndex, layout.coding.levels)
					if err != nil {
						return err
					}
					scale := quantizationScale(info.Precision, band.orientation, step)
					distortionWeight := weight * layout.coding.rateWeight(level, band.orientation)
					if !layout.coding.reversible {
						distortionWeight *= scale * scale
					}
					limit := int64(1) << max(0, band.maxPlanes)
					for i := range band.blocks {
						block := &band.blocks[i]
						need, err := work.addEncode(block.bounds.Dx()*block.bounds.Dy(), available)
						if err != nil {
							return err
						}
						tasks = append(tasks, encodeBlockTask{
							block:            block,
							bandBounds:       band.bounds,
							xOffset:          xOffset,
							yOffset:          yOffset,
							orientation:      band.orientation,
							comp:             uint8(c),
							maxPlanes:        band.maxPlanes,
							scale:            scale,
							distortionWeight: distortionWeight,
							limit:            limit,
							memory:           need,
						})
					}
				}
			}
		}
	}
	results := make([]encodedBlockResult, work.count)
	needRates := len(t.rates) > 0
	arena := newEncodeBlockArena(work.count, needRates, t.budget.limit, t.budget.used)
	err := work.runTasksWithPool(ctx, pool, workers, available, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		c := task.comp
		var buffer *codeBlock
		if reuseBlock {
			buffer = scratch.block
		}
		use32 := task.maxPlanes <= 30
		b, err := reuseCodeBlock(buffer, task.block.bounds.Dx(), task.block.bounds.Dy(), task.orientation, styles[c], use32, Limits{MaxMemoryBytes: task.memory})
		if err != nil {
			return err
		}
		planes, initBase, initROI, err := loadEncodeBlock(b, samples[c], masks[c], strides[c], task.bandBounds, task.block.bounds, task.xOffset, task.yOffset, reversibles[c], task.scale, task.limit, rois[c], needRates)
		if err != nil {
			return err
		}
		encoded, points, prefixes, err := encodePreparedBlockWithArena(wctx, b, planes, initBase, initROI, needRates, task.distortionWeight, scratch, arena)
		if err != nil {
			return err
		}
		results[idx] = encodedBlockResult{index: int(task.block.encodeIndex), encoded: encoded, points: points, prefixes: prefixes}
		return nil
	})
	if err != nil {
		return err
	}
	t.budget.used += arena.used
	for _, r := range results {
		t.encoded[r.index] = r.encoded
		if needRates {
			if r.prefixes != nil {
				if len(t.prefixes) == 0 {
					if err := t.budget.add(uint64(t.blockCount), 24); err != nil {
						return err
					}
					t.prefixes = make([][]ratePoint, t.blockCount)
				}
				t.prefixes[r.index] = r.prefixes
			}
			t.rates[r.index].points = r.points
		}
	}
	for c := range count {
		layout := &t.layouts[first+c]
		if layout.roi != 0 {
			for _, resolution := range layout.resolutions {
				for _, precinct := range resolution.precincts {
					for i := range precinct.bands {
						precinct.bands[i].maxPlanes += int(layout.roi)
					}
				}
			}
		}
	}
	return nil
}

// setTiles 校验并复制瓦片选项，统计瓦片首段的参数长度和内存用量
// 入参: ctx 上下文, options 全局编码选项
// 返回: error 错误信息
func (p *encodingPlan) setTiles(ctx context.Context, options EncodeOptions) error {
	if len(options.Tiles) == 0 {
		return nil
	}
	if len(options.Tiles) > p.columns*p.rows {
		return fmt.Errorf("too many tile options")
	}
	memory, err := checkedProduct("tile parameter memory", uint64(len(options.Tiles)), 512, p.limits.MaxMemoryBytes)
	if err != nil {
		return err
	}
	if memory == p.limits.MaxMemoryBytes {
		return &LimitError{Resource: "tile parameter memory", Limit: p.limits.MaxMemoryBytes, Required: memory + 1}
	}
	p.limits.MaxMemoryBytes -= memory
	p.tiles = make(map[int]encodingParameters, len(options.Tiles))
	for _, tile := range options.Tiles {
		if err := ctx.Err(); err != nil {
			return err
		}
		if tile.Index < 0 || tile.Index >= p.columns*p.rows {
			return fmt.Errorf("invalid tile index")
		}
		if _, ok := p.tiles[tile.Index]; ok {
			return fmt.Errorf("duplicate tile options")
		}
		selected, temporary, err := p.tileOptions(options, tile)
		if err != nil {
			return fmt.Errorf("tile %d: %w", tile.Index, err)
		}
		local, err := makeEncodingPlanContext(ctx, p.info, selected)
		if err != nil {
			return fmt.Errorf("tile %d: %w", tile.Index, err)
		}
		local.limits.MaxMemoryBytes += temporary
		if len(local.volumes) == 0 && len(p.volumes) != 0 {
			if err := local.setProgressions([]ProgressionChange{{Order: local.progression}}); err != nil {
				return fmt.Errorf("tile %d: %w", tile.Index, err)
			}
		}
		if !p.sameCodingHeader(local) {
			writer := codestreamWriter{ctx: ctx, w: io.Discard}
			if err := writer.codingHeader(local); err != nil {
				return fmt.Errorf("tile %d: %w", tile.Index, err)
			}
			local.parameterBytes = writer.written
		}
		p.tiles[tile.Index] = local.encodingParameters
		p.tileRates = p.tileRates || tile.Layers != nil
		p.limits = local.limits
	}
	return nil
}

// tileOptions 合并全局选项和瓦片选项，瓦片未指定的选项沿用全局值
// 入参: options 全局选项, tile 瓦片选项
// 返回: *EncodeOptions 合并后的选项, uint64 临时选项占用的内存预算, error 错误信息
func (p encodingPlan) tileOptions(options EncodeOptions, tile TileOptions) (*EncodeOptions, uint64, error) {
	inherited := options.Quantization
	options.Tiles = nil
	options.Metadata = nil
	options.Limits = p.limits
	options.TileSize = p.tileSize
	options.TileOrigin = &p.tileOrigin
	options.DecompositionLevels = &p.coding.levels
	if tile.Wavelet != nil {
		options.Wavelet = *tile.Wavelet
	}
	if tile.DecompositionLevels != nil {
		options.DecompositionLevels = tile.DecompositionLevels
		if *tile.DecompositionLevels != p.coding.levels {
			options.PrecinctSizes = nil
		}
	}
	if tile.CodeBlockSize != (image.Point{}) {
		options.CodeBlockSize = tile.CodeBlockSize
	}
	if tile.CodeBlockStyle != nil {
		options.CodeBlockStyle = *tile.CodeBlockStyle
	}
	if tile.Quantization != nil {
		options.Quantization = tile.Quantization
	} else if options.Quantization != nil && options.Quantization.Style != QuantizationDerived {
		levels := *options.DecompositionLevels
		if levels >= 0 && levels <= 32 && len(options.Quantization.Steps) >= 3*levels+1 {
			quant := *options.Quantization
			quant.Steps = quant.Steps[:3*levels+1]
			options.Quantization = &quant
		}
	}
	if tile.Components != nil {
		options.Components = tile.Components
	}
	if len(tile.PrecinctSizes) != 0 {
		options.PrecinctSizes = tile.PrecinctSizes
	}
	if tile.Progression != nil {
		options.Progression = *tile.Progression
	}
	if tile.ProgressionChanges != nil {
		options.ProgressionChanges = tile.ProgressionChanges
	}
	if tile.ColorTransform != nil {
		options.ColorTransform = *tile.ColorTransform
	}
	if tile.ROI != nil {
		options.ROI = tile.ROI
	}
	if tile.Layers != nil {
		options.Layers = tile.Layers
	}
	if tile.TilePartPackets != nil {
		options.TilePartPackets = *tile.TilePartPackets
	}
	if tile.SOP != nil {
		options.SOP = *tile.SOP
	}
	if tile.EPH != nil {
		options.EPH = *tile.EPH
	}
	if tile.PLT != nil {
		options.PLT = *tile.PLT
	}
	if tile.PPT != nil {
		options.PPT = *tile.PPT
	}
	if inherited == nil || tile.Quantization != nil || len(options.Components) == 0 {
		return &options, 0, nil
	}
	memory, err := checkedProduct("tile option memory", uint64(len(options.Components)), 192, options.Limits.MaxMemoryBytes)
	if err != nil {
		return nil, 0, err
	}
	if memory == options.Limits.MaxMemoryBytes {
		return nil, 0, &LimitError{Resource: "tile option memory", Limit: options.Limits.MaxMemoryBytes, Required: memory + 1}
	}
	options.Limits.MaxMemoryBytes -= memory
	components := make([]ComponentOptions, len(options.Components))
	copy(components, options.Components)
	for i := range components {
		if components[i].Quantization != nil {
			continue
		}
		levels := *options.DecompositionLevels
		if components[i].DecompositionLevels != nil {
			levels = *components[i].DecompositionLevels
		}
		quant := *inherited
		if quant.Style != QuantizationDerived && levels >= 0 && levels <= 32 && len(quant.Steps) >= 3*levels+1 {
			quant.Steps = quant.Steps[:3*levels+1]
		}
		components[i].Quantization = &quant
	}
	options.Components = components
	return &options, memory, nil
}

// tilePlan 应用瓦片专用参数，沿用全局预算和图像网格
// 入参: index 瓦片索引
// 返回: encodingPlan 瓦片编码参数
func (p encodingPlan) tilePlan(index int) encodingPlan {
	if parameters, ok := p.tiles[index]; ok {
		p.encodingParameters = parameters
	}
	return p
}

// sameCodingHeader 判断瓦片能否直接沿用主头参数，避免重复写入相同标记
// 入参: local 瓦片编码参数
// 返回: bool 是否可沿用主头参数
func (p encodingPlan) sameCodingHeader(local encodingPlan) bool {
	if p.progression != local.progression || p.layerCount != local.layerCount || p.mct != local.mct || p.sop != local.sop || p.eph != local.eph || !equalCoding(p.coding, local.coding) || !slices.Equal(p.volumes, local.volumes) {
		return false
	}
	for c := range p.info.Components {
		if !equalCoding(p.componentCoding(c), local.componentCoding(c)) || !equalQuantization(p.componentQuantization(c), local.componentQuantization(c)) {
			return false
		}
	}
	return true
}

// walkPackets 重置跨层状态并按渐进顺序访问数据包，复用静态zeroPlanes树结构避免反复重建
// 入参: ctx 上下文, plan 编码参数, visit 数据包回调
// 返回: error 错误信息
func (t *tileEncoding) walkPackets(ctx context.Context, plan encodingPlan, visit func(packetAddress) error) error {
	hasLayers := len(t.layerPts) > 0
	layerStride := t.layerCount
	initZero := !t.zeroPlanesInit
	for _, layout := range t.layouts {
		for _, resolution := range layout.resolutions {
			for p := range resolution.precincts {
				if err := ctx.Err(); err != nil {
					return err
				}
				precinct := &resolution.precincts[p]
				precinct.nextLayer = 0
				for _, band := range precinct.bands {
					if len(band.blocks) == 0 {
						continue
					}
					initializeTagTree(band.inclusion, func(i int) uint32 {
						block := &band.blocks[i]
						block.passes, block.lengthBits = 0, 3
						idx := int(block.encodeIndex)
						if hasLayers {
							base := idx * layerStride
							for layer := range plan.layerCount {
								if t.layerPts[base+layer].passes > 0 {
									return uint32(layer)
								}
							}
							return uint32(plan.layerCount)
						}
						if t.encoded[idx].bitPlanes == 0 {
							return uint32(plan.layerCount)
						}
						return 0
					})
					if initZero {
						initializeTagTree(band.zeroPlanes, func(i int) uint32 {
							idx := int(band.blocks[i].encodeIndex)
							return uint32(band.maxPlanes - t.encoded[idx].bitPlanes)
						})
					} else {
						resetTagTreeState(band.zeroPlanes)
					}
				}
			}
		}
	}
	t.zeroPlanesInit = true
	volume := progressionVolume{order: plan.progression, componentEnd: len(t.layouts), resolutionEnd: plan.maxLevels() + 1, layerEnd: plan.layerCount}
	if len(plan.volumes) == 0 {
		return walkPacketVolumeBudget(ctx, t.layouts, volume, plan.limits, &t.budget, visit)
	}
	for _, volume := range plan.volumes {
		volume.layerEnd = min(volume.layerEnd, plan.layerCount)
		if err := walkPacketVolumeBudget(ctx, t.layouts, volume, plan.limits, &t.budget, visit); err != nil {
			return err
		}
	}
	return nil
}

// measurePackets 统计数据包长度，通过回调提供各包及包头的字节数
// 包长包含已启用的SOP和EPH，包头长度包含已启用的EPH但不包含SOP
// 入参: ctx 上下文, plan 编码参数, visit 长度回调，nil时仅统计
// 返回: uint64 数据包总字节数, int 最大包头字节数, error 错误信息
func (t *tileEncoding) measurePackets(ctx context.Context, plan encodingPlan, visit func(uint64, int) error) (uint64, int, error) {
	var length uint64
	maximum := 0
	err := t.walkPackets(ctx, plan, func(address packetAddress) error {
		writer := packetWriter{countOnly: true}
		if err := t.packetHeader(&writer, address.area, address.layer); err != nil {
			return err
		}
		headerLength := writer.length
		if plan.eph {
			headerLength += 2
		}
		packetLength := uint64(headerLength)
		if plan.sop {
			packetLength += 6
		}
		maximum = max(maximum, headerLength)
		for _, band := range address.area.bands {
			for i := range band.blocks {
				if err := t.contribution(&band.blocks[i], address.layer, func(segment blockSegment) error {
					packetLength += uint64(len(segment.data))
					return nil
				}); err != nil {
					return err
				}
			}
		}
		length += packetLength
		if visit != nil {
			return visit(packetLength, headerLength)
		}
		return nil
	})
	return length, maximum, err
}

// packetHeader 写入当前质量层的数据包头，并更新码块及标签树状态
// 入参: writer 包头写入器, area 数据包区域, layer 质量层索引
// 返回: error 错误信息
func (t *tileEncoding) packetHeader(writer *packetWriter, area *precinctLayout, layer int) error {
	present := uint8(0)
	for _, band := range area.bands {
		for i := range band.blocks {
			previous, current := t.layerPoints(&band.blocks[i], layer)
			if current.passes > previous.passes {
				present = 1
				break
			}
		}
		if present != 0 {
			break
		}
	}
	writer.bit(present)
	if present == 0 {
		writer.align()
		return nil
	}
	for _, band := range area.bands {
		for i := range band.blocks {
			state := &band.blocks[i]
			block := t.encoded[state.encodeIndex]
			previous, current := t.layerPoints(state, layer)
			passes := current.passes - previous.passes
			if state.passes == 0 {
				if err := band.inclusion.encode(writer, i, uint32(layer+1)); err != nil {
					return err
				}
			} else if passes > 0 {
				writer.bit(1)
			} else {
				writer.bit(0)
			}
			if passes == 0 {
				continue
			}
			if state.passes == 0 {
				if err := band.zeroPlanes.encode(writer, i, uint32(band.maxPlanes-block.bitPlanes+1)); err != nil {
					return err
				}
			}
			lengthBits := state.lengthBits
			if err := t.contribution(state, layer, func(segment blockSegment) error {
				lengthBits = max(lengthBits, bits.Len(uint(len(segment.data)))-bits.Len(uint(segment.passes))+1)
				return nil
			}); err != nil {
				return err
			}
			if err := writer.writePassCount(passes); err != nil {
				return err
			}
			for n := state.lengthBits; n < lengthBits; n++ {
				writer.bit(1)
			}
			writer.bit(0)
			if err := t.contribution(state, layer, func(segment blockSegment) error {
				return writer.bits(uint64(len(segment.data)), lengthBits+bits.Len(uint(segment.passes))-1)
			}); err != nil {
				return err
			}
			state.passes, state.lengthBits = int32(current.passes), lengthBits
		}
	}
	writer.align()
	return nil
}

// layerPoints 返回码块在上一质量层和当前质量层的截断点
// 入参: block 码块, layer 质量层索引
// 返回: ratePoint 上一层截断点, ratePoint 当前层截断点
func (t *tileEncoding) layerPoints(block *packetBlock, layer int) (ratePoint, ratePoint) {
	idx := int(block.encodeIndex)
	if len(t.layerPts) > 0 {
		base := idx * t.layerCount
		var previous ratePoint
		if layer > 0 {
			previous = t.layerPts[base+layer-1]
		}
		return previous, t.layerPts[base+layer]
	}
	var previous, current ratePoint
	for _, segment := range t.encoded[idx].segments {
		current.passes += segment.passes
		current.rate += len(segment.data)
	}
	if layer > 0 {
		previous = current
	}
	return previous, current
}

// contribution 逐段访问当前质量层新增的码字，不复制数据
// 入参: block 码块, layer 质量层索引, visit 码段回调
// 返回: error 错误信息
func (t *tileEncoding) contribution(block *packetBlock, layer int, visit func(blockSegment) error) error {
	previous, current := t.layerPoints(block, layer)
	if previous.passes == current.passes {
		return nil
	}
	passOffset, byteOffset := 0, 0
	for _, segment := range t.encoded[block.encodeIndex].segments {
		start, end := max(previous.passes, passOffset), min(current.passes, passOffset+segment.passes)
		if end > start {
			lo, hi := max(0, previous.rate-byteOffset), min(len(segment.data), current.rate-byteOffset)
			if lo < 0 || hi < lo || hi > len(segment.data) {
				return FormatError("encoded layer segment range")
			}
			if err := visit(blockSegment{passes: end - start, data: segment.data[lo:hi]}); err != nil {
				return err
			}
		}
		passOffset += segment.passes
		byteOffset += len(segment.data)
		if passOffset >= current.passes {
			break
		}
	}
	return nil
}

// setProgressions 校验并复制渐进顺序及适用范围，确保覆盖全部数据包
// 入参: changes 渐进顺序变更列表
// 返回: error 错误信息
func (p *encodingPlan) setProgressions(changes []ProgressionChange) error {
	if len(changes) == 0 {
		return nil
	}
	levels := p.maxLevels()
	width := 7
	if len(p.info.Components) >= 257 {
		width = 9
	}
	if len(changes) > 65533/width {
		return fmt.Errorf("too many progression changes")
	}
	memory := uint64(len(changes)) * 48
	if memory*2 >= p.limits.MaxMemoryBytes {
		return &LimitError{Resource: "progression memory", Limit: p.limits.MaxMemoryBytes, Required: memory*2 + 1}
	}
	volumes := make([]progressionVolume, len(changes))
	for i, change := range changes {
		if change.ComponentEnd == 0 {
			change.ComponentEnd = len(p.info.Components)
		}
		if change.ResolutionEnd == 0 {
			change.ResolutionEnd = levels + 1
		}
		if change.LayerEnd == 0 {
			change.LayerEnd = p.layerCount
		}
		if change.Order > CPRL || change.ComponentStart < 0 || change.ComponentStart >= change.ComponentEnd || change.ComponentEnd > len(p.info.Components) || change.ResolutionStart < 0 || change.ResolutionStart >= change.ResolutionEnd || change.ResolutionEnd > 33 || change.LayerEnd < 1 || change.LayerEnd > p.layerCount {
			return fmt.Errorf("invalid progression change %d", i)
		}
		if change.Order == RPCL || change.Order == PCRL {
			for _, c := range p.info.Components[change.ComponentStart:change.ComponentEnd] {
				if !powerOfTwo(int(c.XStep)) || !powerOfTwo(int(c.YStep)) {
					return fmt.Errorf("progression requires power-of-two sampling")
				}
			}
		}
		volumes[i] = progressionVolume{order: change.Order, componentStart: change.ComponentStart, componentEnd: change.ComponentEnd, resolutionStart: change.ResolutionStart, resolutionEnd: change.ResolutionEnd, layerEnd: change.LayerEnd}
	}
	ordered := slices.Clone(volumes)
	slices.SortFunc(ordered, func(a, b progressionVolume) int { return cmp.Compare(a.componentStart, b.componentStart) })
	for resolution := 0; resolution <= levels; resolution++ {
		end := 0
		for _, volume := range ordered {
			if volume.layerEnd == p.layerCount && volume.resolutionStart <= resolution && volume.resolutionEnd > resolution {
				if volume.componentStart > end {
					for end < volume.componentStart && p.componentCoding(end).levels < resolution {
						end++
					}
					if volume.componentStart > end {
						break
					}
				}
				end = max(end, volume.componentEnd)
			}
		}
		for end < len(p.info.Components) && p.componentCoding(end).levels < resolution {
			end++
		}
		if end != len(p.info.Components) {
			return fmt.Errorf("progression changes do not cover all packets")
		}
	}
	p.volumes = volumes
	p.limits.MaxMemoryBytes -= memory
	return nil
}

// add 按七位分组编码数据包长度，每个长度值完整写入同一标记段
// 入参: length 数据包字节数, budget 内存预算，nil时仅统计长度
// 返回: error 错误信息
func (p *packetLengthEncoding) add(length uint64, budget *layoutBudget) error {
	count := max(1, (bits.Len64(length)+6)/7)
	start := p.markers == 0 || p.payload+count > packetLengthPayload
	if start && p.markers == 256 {
		return &LimitError{Resource: "encoded PLT markers", Limit: 256, Required: 257}
	}
	var buffer [15]byte
	offset := 0
	if start {
		binary.BigEndian.PutUint16(buffer[:2], markerPLT)
		buffer[4] = byte(p.markers)
		offset = 5
	}
	for i := range count {
		value := byte(length >> (7 * (count - i - 1)) & 127)
		if i != count-1 {
			value |= 128
		}
		buffer[offset+i] = value
	}
	if budget != nil {
		var err error
		p.data, err = appendBudgetedSlice(p.data, buffer[:offset+count], budget, 1)
		if err != nil {
			return err
		}
	}
	if start {
		p.markers++
		p.payload = 0
	}
	p.payload += count
	p.length += uint64(offset + count)
	if budget != nil {
		binary.BigEndian.PutUint16(p.data[len(p.data)-p.payload-3:], uint16(p.payload+3))
	}
	return nil
}

// add 统计PPT所需字节数，包头及其EPH不得跨越标记段
// 入参: length 包头字节数，包含可选EPH
// 返回: bool 是否开始新标记段, error 错误信息
func (p *packedHeaderEncoding) add(length int) (bool, error) {
	if length < 1 || length > packedHeaderPayload {
		return false, FormatError("packet header exceeds PPT marker capacity")
	}
	start := p.markers == 0 || length > packedHeaderPayload-p.payload
	if start {
		if p.markers == 256 {
			return false, &LimitError{Resource: "encoded PPT markers", Limit: 256, Required: 257}
		}
		p.markers++
		p.payload = 0
		p.length += 5
	}
	p.payload += length
	p.length += uint64(length)
	return start, nil
}

// append 将包头写入预分配缓冲，并更新所在PPT标记段的长度
// 入参: header 包头及可选EPH
// 返回: error 错误信息
func (p *packedHeaderEncoding) append(header []byte) error {
	next := *p
	start, err := next.add(len(header))
	if err != nil {
		return err
	}
	if next.length > uint64(cap(p.data)) {
		return &LimitError{Resource: "packed header buffer", Limit: uint64(cap(p.data)), Required: next.length}
	}
	data := p.data[:int(next.length)]
	offset := int(p.length)
	if start {
		binary.BigEndian.PutUint16(data[offset:], markerPPT)
		data[offset+4] = byte(next.markers - 1)
		offset += 5
	}
	copy(data[offset:], header)
	binary.BigEndian.PutUint16(data[len(data)-next.payload-3:], uint16(next.payload+3))
	next.data = data
	*p = next
	return nil
}
