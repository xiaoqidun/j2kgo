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
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"sync"
	"sync/atomic"
)

// displayMetadataMemory 显示参数及标准图像结构的内存预算
const displayMetadataMemory uint64 = 512

// sYCC到sRGB的标准转换系数常量
const (
	syccCrR = 1.402
	syccCbG = 0.114 * 1.772 / 0.587
	syccCrG = 0.299 * 1.402 / 0.587
	syccCbB = 1.772
)

// iccTransformMemory 颜色转换参数的内存预算，不含原始配置及查找表
const iccTransformMemory uint64 = 512

// sRGB输出传递函数分段查表的区间边界、步数及保守误差上界
const (
	srgbLinearCut   = 0.0031308
	srgbSeg1End     = 0.03125
	srgbSeg2End     = 0.125
	srgbSeg1Steps   = 2048
	srgbSeg2Steps   = 2048
	srgbSeg3Steps   = 4096
	srgbSeg1Scale   = float64(srgbSeg1Steps) / (srgbSeg1End - srgbLinearCut)
	srgbSeg2Scale   = float64(srgbSeg2Steps) / (srgbSeg2End - srgbSeg1End)
	srgbSeg3Scale   = float64(srgbSeg3Steps) / (1.0 - srgbSeg2End)
	srgbLUTErrBound = 8e-8
)

// iccDisplayMatrix D50白点下XYZ到线性sRGB的转换矩阵
var iccDisplayMatrix = makeICCDisplayMatrix()

// srgbTables 预计算的sRGB高精度分段查找表
var srgbTables = makeSRGBTransferTables()

// sycc8Tables 预计算的8位sYCC到sRGB查表
var sycc8Tables = makeSYCC8Tables()

// scale8Tables 预计算的1至8位通道缩放查找表
var scale8Tables = makeScale8Tables()

// displayPlan 保存显示网格、通道顺序、预计算偏移及输出颜色模型
type displayPlan struct {
	grid          image.Rectangle
	step          int
	colors        [3]int
	precisions    [3]uint8
	signed        [3]bool
	count         int
	alpha         int
	alphaPrec     uint8
	premultiplied bool
	wide          bool
	space         ColorSpace
	cbOffset      float64
	crOffset      float64
	icc           *iccTransform
	model         color.Model
	bytesPerPixel int
}

// directDisplayTarget 保存Direct-to-Image融合输出的目标像素缓冲与布局参数
type directDisplayTarget struct {
	pix    []byte
	grid   image.Rectangle
	stride int
	plan   displayPlan
}

// srgbTransferTables 保存三段非均匀分布的sRGB输出传递函数查找表
type srgbTransferTables struct {
	seg1 [srgbSeg1Steps + 1]float64
	seg2 [srgbSeg2Steps + 1]float64
	seg3 [srgbSeg3Steps + 1]float64
}

// sycc8LookupTables 保存8位sYCC到sRGB转换的5张预计算查表
type sycc8LookupTables struct {
	y   [256]float64
	cbG [256]float64
	cbB [256]float64
	crR [256]float64
	crG [256]float64
}

// iccTransform 保存JP2受限ICC的曲线与合成矩阵
type iccTransform struct {
	count  int
	curves [3]iccCurve
	matrix [3][3]float64
	input  [3][]float64
}

// iccCurve 引用ICC曲线数据，不复制采样表
type iccCurve struct {
	table []byte
	kind  uint16
	param [7]float64
}

// iccTag 保存受限ICC转换所需的标签
type iccTag struct {
	name string
	data []byte
}

// makeDisplayPlan 根据颜色空间和通道定义确定输出格式，不推断多分量裸码流的颜色空间
// 入参: ctx 上下文, info 图像信息
// 返回: displayPlan 显示参数, error 错误信息
func makeDisplayPlan(ctx context.Context, info Info) (displayPlan, error) {
	return buildDisplayPlan(ctx, info, false)
}

// makeDisplayPlanConfig 轻量构造配置显示参数，解析ICC时仅读前20字节色彩空间签名并跳过完整LUT与矩阵解析
// 入参: ctx 上下文, info 图像信息
// 返回: displayPlan 显示参数, error 错误信息
func makeDisplayPlanConfig(ctx context.Context, info Info) (displayPlan, error) {
	return buildDisplayPlan(ctx, info, true)
}

// buildDisplayPlan 按完整或轻量模式构建显示参数与颜色模型
// 入参: ctx 上下文, info 图像信息, configOnly 是否跳过完整ICC曲线和矩阵解析
// 返回: displayPlan 显示参数, error 错误信息
func buildDisplayPlan(ctx context.Context, info Info, configOnly bool) (displayPlan, error) {
	plan := displayPlan{colors: [3]int{0, 1, 2}, alpha: -1, space: info.ColorSpace}
	if err := ctx.Err(); err != nil {
		return plan, err
	}
	hasICC := len(info.ICCProfile) != 0
	if hasICC {
		if configOnly {
			if len(info.ICCProfile) < 20 {
				return plan, FormatError("ICC profile header")
			}
			switch string(info.ICCProfile[16:20]) {
			case "GRAY":
				plan.space = ColorGray
			case "RGB ":
				plan.space = ColorSRGB
			default:
				return plan, UnsupportedError("JP2 requires an ICC gray or matrix RGB profile")
			}
		} else {
			transform, err := readRestrictedICC(ctx, info.ICCProfile)
			if err != nil {
				return plan, err
			}
			plan.icc = &transform
			plan.space = ColorSRGB
			if transform.count == 1 {
				plan.space = ColorGray
			}
		}
	}
	if plan.space == ColorUnknown && channelCount(info) == 1 {
		plan.space = ColorGray
	}
	switch plan.space {
	case ColorGray:
		plan.count = 1
	case ColorSRGB, ColorSYCC:
		plan.count = 3
	default:
		return plan, UnsupportedError("display color space is unspecified or unsupported")
	}
	if channelCount(info) < plan.count {
		return plan, FormatError("insufficient display channels")
	}
	alpha := [3]int{-1, -1, -1}
	var premultiplied [3]bool
	for _, channel := range info.Channels {
		if channel.Association == 65535 || channel.Type == ChannelUnspecified {
			continue
		}
		if channel.Type == ChannelColor {
			if channel.Association >= 1 && int(channel.Association) <= plan.count {
				plan.colors[channel.Association-1] = int(channel.Index)
			}
			continue
		}
		for i := range plan.count {
			if channel.Association == 0 || int(channel.Association) == i+1 {
				alpha[i] = int(channel.Index)
				premultiplied[i] = channel.Type == ChannelPremultiplied
			}
		}
	}
	plan.alpha, plan.premultiplied = alpha[0], premultiplied[0]
	for i := range plan.count {
		if alpha[i] != plan.alpha || premultiplied[i] != plan.premultiplied {
			return plan, UnsupportedError("independent channel opacity requires raw raster access")
		}
	}
	for i := range plan.count {
		c := channelSpec(info, plan.colors[i])
		if c.Signed && !hasICC {
			return plan, FormatError("enumerated display requires unsigned channels")
		}
		if c.Precision > 16 {
			return plan, UnsupportedError("display precision exceeds standard color models")
		}
		if componentBounds(info.Bounds, c).Empty() {
			return plan, FormatError("empty display channel")
		}
		plan.precisions[i] = c.Precision
		plan.signed[i] = c.Signed
		plan.wide = plan.wide || c.Precision > 8
	}
	if plan.alpha >= 0 {
		c := channelSpec(info, plan.alpha)
		if c.Signed {
			return plan, FormatError("enumerated display requires unsigned channels")
		}
		if c.Precision > 16 {
			return plan, UnsupportedError("display precision exceeds standard color models")
		}
		if componentBounds(info.Bounds, c).Empty() {
			return plan, FormatError("empty display channel")
		}
		plan.alphaPrec = c.Precision
		plan.wide = plan.wide || c.Precision > 8
	}
	if plan.space == ColorSYCC {
		plan.cbOffset = float64(int64(1)<<(plan.precisions[1]-1)) / float64(int64(1)<<plan.precisions[1]-1)
		plan.crOffset = float64(int64(1)<<(plan.precisions[2]-1)) / float64(int64(1)<<plan.precisions[2]-1)
	}
	plan.step = displayStep(info)
	plan.grid = displayGrid(info.Bounds, plan.step)
	plan.model, plan.bytesPerPixel = color.NRGBAModel, 4
	if plan.wide {
		plan.model, plan.bytesPerPixel = color.NRGBA64Model, 8
	}
	if plan.premultiplied || plan.alpha < 0 {
		plan.model = color.RGBAModel
		if plan.wide {
			plan.model = color.RGBA64Model
		}
	}
	if plan.count == 1 && plan.alpha < 0 {
		plan.model, plan.bytesPerPixel = color.GrayModel, 1
		if plan.wide {
			plan.model, plan.bytesPerPixel = color.Gray16Model, 2
		}
	}
	return plan, nil
}

// renderRasterImage 按显示参数生成独立图像，并限制内存用量
// 入参: ctx 上下文, raster 原始图像, plan 显示参数, limits 可用预算
// 返回: image.Image 显示图像, error 错误信息
func renderRasterImage(ctx context.Context, raster *Raster, plan displayPlan, limits Limits) (image.Image, error) {
	return renderRasterImageWorkers(ctx, raster, plan, limits, 0)
}

// renderRasterImageWorkers 按显示参数和并发上限生成独立图像，并限制内存用量
// 入参: ctx 上下文, raster 原始图像, plan 显示参数, limits 可用预算, workers 并发上限
// 返回: image.Image 显示图像, error 错误信息
func renderRasterImageWorkers(ctx context.Context, raster *Raster, plan displayPlan, limits Limits, workers int) (image.Image, error) {
	return renderRasterImageWithPool(ctx, raster, plan, limits, workers, nil)
}

// renderRasterImageWithPool 复用持久化工作池按显示参数生成独立图像，并限制内存用量
// 入参: ctx 上下文, raster 原始图像, plan 显示参数, limits 可用预算, workers 并发上限, pool 持久化工作池，可为nil
// 返回: image.Image 显示图像, error 错误信息
func renderRasterImageWithPool(ctx context.Context, raster *Raster, plan displayPlan, limits Limits, workers int, pool *waveletPool) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	memory, err := plan.memory(limits)
	if err != nil {
		return nil, err
	}
	extraBudget := limits.MaxMemoryBytes - memory
	pixels := uint64(plan.grid.Dx()) * uint64(plan.grid.Dy())
	if plan.icc != nil && !plan.premultiplied && pixels >= 256 {
		if err := plan.icc.prepare(ctx, raster.info, plan.colors, pixels, extraBudget); err != nil {
			return nil, err
		}
		for i := range plan.icc.count {
			lutMem := uint64(len(plan.icc.input[i])) * 8
			if lutMem <= extraBudget {
				extraBudget -= lutMem
			}
		}
	}
	m, data := displayImage(plan)
	if ok, err := renderFast8(ctx, data, raster, plan, extraBudget, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	if ok, err := renderFast16(ctx, data, raster, plan, extraBudget, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	if ok, err := renderFastSYCC(ctx, data, raster, plan, extraBudget, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	if ok, err := renderFastICC(ctx, data, raster, plan, extraBudget, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	minRows := max(16, colorParallelSamples/max(1, w))
	if err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, false, func(wctx context.Context, start, end int) error {
		for y := start; y < end; y++ {
			gy := (y + plan.grid.Min.Y) * plan.step
			rowOff := y * w * plan.bytesPerPixel
			for x := 0; x < w; x++ {
				if x&1023 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				offset := rowOff + x*plan.bytesPerPixel
				if err := displayPixel(data[offset:], raster, plan, (x+plan.grid.Min.X)*plan.step, gy); err != nil {
					return err
				}
			}
		}
		return nil
	}); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return m, nil
}

// buildComponentXMap 预计算显示网格每列对应的分量行内列偏移
// 入参: c 分量, grid 显示网格, step 网格步长, budget 剩余查找表预算指针
// 返回: []int 列偏移切片, bool 是否满足预算并创建成功
func buildComponentXMap(c *Component, grid image.Rectangle, step int, budget *uint64) ([]int, bool) {
	w := grid.Dx()
	need := uint64(w) * 8
	if need > *budget {
		return nil, false
	}
	*budget -= need
	table := make([]int, w)
	minX, maxX := c.storage.Min.X, c.storage.Max.X-1
	gx0 := grid.Min.X * step
	xStep, xOff := c.info.XStep, c.info.XOffset
	for x := range w {
		cx := max(minX, min(maxX, registeredCoordinate(gx0+x*step, xStep, xOff)))
		table[x] = cx - minX
	}
	return table, true
}

// componentRowOffset 计算显示行在分量数据切片中的起始字节偏移
// 入参: c 分量, gy 参考网格纵坐标
// 返回: int 字节偏移
func componentRowOffset(c *Component, gy int) int {
	cy := max(c.storage.Min.Y, min(c.storage.Max.Y-1, registeredCoordinate(gy, c.info.YStep, c.info.YOffset)))
	return (cy - c.storage.Min.Y) * c.storage.Dx() * c.width
}

// makeScale16LUT 为低于16位的无符号通道预建到65535满量程的查表，超出预算或高于12位时返回nil
// 入参: precision 通道精度, budget 剩余查找表预算指针
// 返回: []uint16 查表切片
func makeScale16LUT(precision uint8, budget *uint64) []uint16 {
	if precision == 16 || precision > 12 {
		return nil
	}
	count := 1 << precision
	need := uint64(count) * 2
	if need > *budget {
		return nil
	}
	*budget -= need
	table := make([]uint16, count)
	scale := int64(count - 1)
	for v := range count {
		table[v] = uint16((int64(v)*65535 + scale/2) / scale)
	}
	return table
}

// scaleSample16 将无符号通道样本缩放到16位满量程
// 入参: v 样本值, precision 通道精度, lut 可选查表
// 返回: uint16 16位值
func scaleSample16(v uint16, precision uint8, lut []uint16) uint16 {
	if precision == 16 {
		return v
	}
	if len(lut) > 0 {
		return lut[min(int(v), len(lut)-1)]
	}
	scale := int64(1)<<precision - 1
	return uint16((int64(v)*65535 + scale/2) / scale)
}

// readRowUnsignedSample 读取行内指定列偏移的无符号8位或16位样本
// 入参: row 行字节切片, width 单样本字节宽, col 列偏移
// 返回: uint16 样本值
func readRowUnsignedSample(row []byte, width, col int) uint16 {
	if width == 1 {
		return uint16(row[col])
	}
	return binary.LittleEndian.Uint16(row[col*2:])
}

// readRowOffsetSample 读取行内指定列偏移样本并按有符号标志偏移到无符号区间
// 入参: row 行字节切片, width 单样本字节宽, col 列偏移, precision 通道精度, signed 是否有符号
// 返回: int64 偏置后的无符号整数值
func readRowOffsetSample(row []byte, width, col int, precision uint8, signed bool) int64 {
	var u uint64
	if width == 1 {
		u = uint64(row[col])
	} else {
		u = uint64(binary.LittleEndian.Uint16(row[col*2:]))
	}
	if !signed {
		return int64(u)
	}
	shift := 64 - precision
	return (int64(u<<shift) >> shift) + (int64(1) << (precision - 1))
}

// makeScale8Tables 预构建1至8位无符号样本到8位满量程的查找表组
// 返回: [9][256]byte 缩放查找表组
func makeScale8Tables() [9][256]byte {
	var tables [9][256]byte
	for prec := 1; prec <= 8; prec++ {
		if prec == 8 {
			for v := range 256 {
				tables[prec][v] = byte(v)
			}
			continue
		}
		scale := int64(1)<<prec - 1
		for v := range 256 {
			tables[prec][v] = byte((min(int64(v), scale)*255 + scale/2) / scale)
		}
	}
	return tables
}

// syccQuant8 将sYCC转换后的归一化浮点值裁剪到[0,1]并四舍五入量化为8位无符号整数
// 入参: v 归一化通道值
// 返回: uint32 8位量化值
func syccQuant8(v float64) uint32 {
	if v <= 0 {
		return 0
	}
	if v >= 1 {
		return 255
	}
	return uint32(v*255 + 0.5)
}

// syccQuant16 将sYCC转换后的归一化浮点值裁剪到[0,1]并四舍五入量化为16位无符号整数
// 入参: v 归一化通道值
// 返回: uint16 16位量化值
func syccQuant16(v float64) uint16 {
	if v <= 0 {
		return 0
	}
	if v >= 1 {
		return 65535
	}
	return uint16(v*65535 + 0.5)
}

// makeSYCC8Tables 预构建8位sYCC到sRGB转换所需的5张256项只读查找表
// 返回: sycc8LookupTables 8位sYCC查表
func makeSYCC8Tables() sycc8LookupTables {
	var t sycc8LookupTables
	const off = float64(128) / float64(255)
	for i := range 256 {
		t.y[i] = float64(i) / 255.0
		cb := float64(i)/255.0 - off
		cr := float64(i)/255.0 - off
		t.cbG[i] = -syccCbG * cb
		t.cbB[i] = syccCbB * cb
		t.crR[i] = syccCrR * cr
		t.crG[i] = -syccCrG * cr
	}
	return t
}

// clampPremultipliedRGBA8 钳位8位预乘像素行的RGB通道不超过Alpha，保障预乘不变式
// 入参: pix 8位RGBA像素行字节切片
func clampPremultipliedRGBA8(pix []byte) {
	for i := 0; i+4 <= len(pix); i += 4 {
		a := pix[i+3]
		if pix[i] > a {
			pix[i] = a
		}
		if pix[i+1] > a {
			pix[i+1] = a
		}
		if pix[i+2] > a {
			pix[i+2] = a
		}
	}
}

// renderFast8 对无调色板、无颜色变换的无符号8位及以下图像执行零接口装箱直写Pix并行渲染
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, budget 查找表内存预算, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFast8(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, budget uint64, workers int, pool *waveletPool) (bool, error) {
	if plan.wide || plan.icc != nil || plan.space == ColorSYCC || len(raster.info.Mapping) != 0 || len(raster.info.Palette) != 0 {
		return false, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	if w == 0 || h == 0 {
		return true, ctx.Err()
	}
	direct := plan.step == 1
	if direct {
		for i := range plan.count {
			c := &raster.components[plan.colors[i]]
			if c.info.Precision != 8 || c.info.XStep != 1 || c.info.YStep != 1 || c.info.XOffset != 0 || c.info.YOffset != 0 || !plan.grid.In(c.storage) {
				direct = false
				break
			}
		}
		if direct && plan.alpha >= 0 {
			c := &raster.components[plan.alpha]
			if c.info.Precision != 8 || c.info.XStep != 1 || c.info.YStep != 1 || c.info.XOffset != 0 || c.info.YOffset != 0 || !plan.grid.In(c.storage) {
				direct = false
			}
		}
	}
	minRows := max(16, colorParallelSamples/max(1, w))
	if !direct {
		return renderFast8General(ctx, dst, raster, plan, budget, workers, pool, minRows)
	}
	gx, gy := plan.grid.Min.X, plan.grid.Min.Y
	if plan.count == 1 && plan.alpha < 0 {
		c0 := &raster.components[plan.colors[0]]
		s0, b0 := c0.storage.Dx(), (gy-c0.storage.Min.Y)*c0.storage.Dx()+gx-c0.storage.Min.X
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				for x0 := 0; x0 < w; x0 += 4096 {
					if err := wctx.Err(); err != nil {
						return err
					}
					n := min(4096, w-x0)
					off := b0 + y*s0 + x0
					copy(dst[y*w+x0:y*w+x0+n], c0.data[off:off+n])
				}
			}
			return nil
		})
		return true, err
	}
	if plan.count == 1 {
		c0, ca := &raster.components[plan.colors[0]], &raster.components[plan.alpha]
		s0, b0 := c0.storage.Dx(), (gy-c0.storage.Min.Y)*c0.storage.Dx()+gx-c0.storage.Min.X
		sa, ba := ca.storage.Dx(), (gy-ca.storage.Min.Y)*ca.storage.Dx()+gx-ca.storage.Min.X
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				for x0 := 0; x0 < w; x0 += 4096 {
					if err := wctx.Err(); err != nil {
						return err
					}
					n := min(4096, w-x0)
					gRow := c0.data[b0+y*s0+x0 : b0+y*s0+x0+n]
					aRow := ca.data[ba+y*sa+x0 : ba+y*sa+x0+n]
					out := dst[(y*w+x0)*4 : (y*w+x0+n)*4]
					_ = out[n*4-1]
					_ = gRow[n-1]
					_ = aRow[n-1]
					x := 0
					if plan.premultiplied {
						for ; x+2 <= n; x += 2 {
							a0, a1 := aRow[x], aRow[x+1]
							g0, g1 := min(gRow[x], a0), min(gRow[x+1], a1)
							p0 := uint64(g0)*0x00010101 | uint64(a0)<<24
							p1 := uint64(g1)*0x00010101 | uint64(a1)<<24
							binary.LittleEndian.PutUint64(out[x*4:], p0|p1<<32)
						}
						if x < n {
							a0 := aRow[x]
							binary.LittleEndian.PutUint32(out[x*4:], uint32(min(gRow[x], a0))*0x00010101|uint32(a0)<<24)
						}
						continue
					}
					for ; x+2 <= n; x += 2 {
						p0 := uint64(gRow[x])*0x00010101 | uint64(aRow[x])<<24
						p1 := uint64(gRow[x+1])*0x00010101 | uint64(aRow[x+1])<<24
						binary.LittleEndian.PutUint64(out[x*4:], p0|p1<<32)
					}
					if x < n {
						binary.LittleEndian.PutUint32(out[x*4:], uint32(gRow[x])*0x00010101|uint32(aRow[x])<<24)
					}
				}
			}
			return nil
		})
		return true, err
	}
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	s0, b0 := c0.storage.Dx(), (gy-c0.storage.Min.Y)*c0.storage.Dx()+gx-c0.storage.Min.X
	s1, b1 := c1.storage.Dx(), (gy-c1.storage.Min.Y)*c1.storage.Dx()+gx-c1.storage.Min.X
	s2, b2 := c2.storage.Dx(), (gy-c2.storage.Min.Y)*c2.storage.Dx()+gx-c2.storage.Min.X
	if plan.alpha < 0 {
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				rRow := c0.data[b0+y*s0 : b0+y*s0+w]
				gRow := c1.data[b1+y*s1 : b1+y*s1+w]
				bRow := c2.data[b2+y*s2 : b2+y*s2+w]
				out := dst[y*w*4 : (y+1)*w*4]
				simdPackRGBU8ToRGBAOpaque(out, rRow, gRow, bRow)
			}
			return nil
		})
		return true, err
	}
	ca := &raster.components[plan.alpha]
	sa, ba := ca.storage.Dx(), (gy-ca.storage.Min.Y)*ca.storage.Dx()+gx-ca.storage.Min.X
	err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			rRow := c0.data[b0+y*s0 : b0+y*s0+w]
			gRow := c1.data[b1+y*s1 : b1+y*s1+w]
			bRow := c2.data[b2+y*s2 : b2+y*s2+w]
			aRow := ca.data[ba+y*sa : ba+y*sa+w]
			out := dst[y*w*4 : (y+1)*w*4]
			simdPackRGBAU8ToRGBA(out, rRow, gRow, bRow, aRow)
			if plan.premultiplied {
				clampPremultipliedRGBA8(out)
			}
		}
		return nil
	})
	return true, err
}

// renderFast8General 对含子采样、配准偏移或低精度通道的8位RGB与RGBA图像执行紧凑直写Pix并行渲染
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, budget 查找表内存预算, workers 并发上限, pool 持久化工作池, minRows 单Goroutine最小行数
// 返回: bool 是否命中快路径, error 错误信息
func renderFast8General(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, budget uint64, workers int, pool *waveletPool, minRows int) (bool, error) {
	if plan.count != 3 {
		return false, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	x0Map, ok := buildComponentXMap(c0, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	x1Map, ok := buildComponentXMap(c1, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	x2Map, ok := buildComponentXMap(c2, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	lut0 := &scale8Tables[plan.precisions[0]]
	lut1 := &scale8Tables[plan.precisions[1]]
	lut2 := &scale8Tables[plan.precisions[2]]
	rowBytes0, rowBytes1, rowBytes2 := c0.storage.Dx(), c1.storage.Dx(), c2.storage.Dx()
	if plan.alpha < 0 {
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				gy := (y + plan.grid.Min.Y) * plan.step
				off0, off1, off2 := componentRowOffset(c0, gy), componentRowOffset(c1, gy), componentRowOffset(c2, gy)
				row0 := c0.data[off0 : off0+rowBytes0]
				row1 := c1.data[off1 : off1+rowBytes1]
				row2 := c2.data[off2 : off2+rowBytes2]
				out := dst[y*w*4 : (y+1)*w*4]
				_ = out[w*4-1]
				_ = x0Map[w-1]
				_ = x1Map[w-1]
				_ = x2Map[w-1]
				for x := range w {
					rv := uint32(lut0[row0[x0Map[x]]])
					gv := uint32(lut1[row1[x1Map[x]]])
					bv := uint32(lut2[row2[x2Map[x]]])
					binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|0xff000000)
				}
			}
			return nil
		})
		return true, err
	}
	ca := &raster.components[plan.alpha]
	xaMap, ok := buildComponentXMap(ca, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	lutA := &scale8Tables[plan.alphaPrec]
	rowBytesA := ca.storage.Dx()
	err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			gy := (y + plan.grid.Min.Y) * plan.step
			off0, off1, off2, offA := componentRowOffset(c0, gy), componentRowOffset(c1, gy), componentRowOffset(c2, gy), componentRowOffset(ca, gy)
			row0 := c0.data[off0 : off0+rowBytes0]
			row1 := c1.data[off1 : off1+rowBytes1]
			row2 := c2.data[off2 : off2+rowBytes2]
			rowA := ca.data[offA : offA+rowBytesA]
			out := dst[y*w*4 : (y+1)*w*4]
			_ = out[w*4-1]
			_ = x0Map[w-1]
			_ = x1Map[w-1]
			_ = x2Map[w-1]
			_ = xaMap[w-1]
			if plan.premultiplied {
				for x := range w {
					av := uint32(lutA[rowA[xaMap[x]]])
					rv := min(uint32(lut0[row0[x0Map[x]]]), av)
					gv := min(uint32(lut1[row1[x1Map[x]]]), av)
					bv := min(uint32(lut2[row2[x2Map[x]]]), av)
					binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|av<<24)
				}
				continue
			}
			for x := range w {
				rv := uint32(lut0[row0[x0Map[x]]])
				gv := uint32(lut1[row1[x1Map[x]]])
				bv := uint32(lut2[row2[x2Map[x]]])
				av := uint32(lutA[rowA[xaMap[x]]])
				binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|av<<24)
			}
		}
		return nil
	})
	return true, err
}

// renderFast16 对无调色板、无子采样、无颜色变换的高色深图像执行按行分片并行渲染
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, budget 查找表内存预算, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFast16(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, budget uint64, workers int, pool *waveletPool) (bool, error) {
	if !plan.wide || plan.icc != nil || plan.space == ColorSYCC || plan.step != 1 || len(raster.info.Mapping) != 0 || len(raster.info.Palette) != 0 {
		return false, nil
	}
	for i := range plan.count {
		c := &raster.components[plan.colors[i]]
		if c.info.XStep != 1 || c.info.YStep != 1 || c.info.XOffset != 0 || c.info.YOffset != 0 || !plan.grid.In(c.storage) {
			return false, nil
		}
	}
	if plan.alpha >= 0 {
		c := &raster.components[plan.alpha]
		if c.info.XStep != 1 || c.info.YStep != 1 || c.info.XOffset != 0 || c.info.YOffset != 0 || !plan.grid.In(c.storage) {
			return false, nil
		}
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	if w == 0 || h == 0 {
		return true, ctx.Err()
	}
	gx, gy := plan.grid.Min.X, plan.grid.Min.Y
	minRows := max(16, colorParallelSamples/max(1, w))
	var luts [3][]uint16
	for i := range plan.count {
		luts[i] = makeScale16LUT(plan.precisions[i], &budget)
	}
	var alphaLUT []uint16
	if plan.alpha >= 0 {
		alphaLUT = makeScale16LUT(plan.alphaPrec, &budget)
	}
	if plan.count == 1 && plan.alpha < 0 {
		c0 := &raster.components[plan.colors[0]]
		p0, w0, s0 := c0.info.Precision, c0.width, c0.storage.Dx()
		b0 := ((gy-c0.storage.Min.Y)*s0 + gx - c0.storage.Min.X) * w0
		rowStride := s0 * w0
		lut0 := luts[0]
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				src := c0.data[b0+y*rowStride : b0+y*rowStride+w*w0]
				out := dst[y*w*2 : (y+1)*w*2]
				_ = out[w*2-1]
				if w0 == 2 && p0 == 16 {
					for x := range w {
						binary.BigEndian.PutUint16(out[x*2:], binary.LittleEndian.Uint16(src[x*2:]))
					}
					continue
				}
				if w0 == 2 && len(lut0) > 0 {
					maxIdx := len(lut0) - 1
					for x := range w {
						binary.BigEndian.PutUint16(out[x*2:], lut0[min(int(binary.LittleEndian.Uint16(src[x*2:])), maxIdx)])
					}
					continue
				}
				for x := range w {
					binary.BigEndian.PutUint16(out[x*2:], scaleSample16(readRowUnsignedSample(src, w0, x), p0, lut0))
				}
			}
			return nil
		})
		return true, err
	}
	if plan.count == 1 {
		c0, ca := &raster.components[plan.colors[0]], &raster.components[plan.alpha]
		p0, pa := c0.info.Precision, ca.info.Precision
		w0, wa := c0.width, ca.width
		s0, sa := c0.storage.Dx()*w0, ca.storage.Dx()*wa
		b0 := ((gy-c0.storage.Min.Y)*c0.storage.Dx() + gx - c0.storage.Min.X) * w0
		ba := ((gy-ca.storage.Min.Y)*ca.storage.Dx() + gx - ca.storage.Min.X) * wa
		lut0 := luts[0]
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				gRow := c0.data[b0+y*s0 : b0+y*s0+w*w0]
				aRow := ca.data[ba+y*sa : ba+y*sa+w*wa]
				out := dst[y*w*8 : (y+1)*w*8]
				_ = out[w*8-1]
				for x := range w {
					g := scaleSample16(readRowUnsignedSample(gRow, w0, x), p0, lut0)
					a := scaleSample16(readRowUnsignedSample(aRow, wa, x), pa, alphaLUT)
					if plan.premultiplied && g > a {
						g = a
					}
					off := x * 8
					binary.BigEndian.PutUint16(out[off:], g)
					binary.BigEndian.PutUint16(out[off+2:], g)
					binary.BigEndian.PutUint16(out[off+4:], g)
					binary.BigEndian.PutUint16(out[off+6:], a)
				}
			}
			return nil
		})
		return true, err
	}
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	p0, p1, p2 := c0.info.Precision, c1.info.Precision, c2.info.Precision
	w0, w1, w2 := c0.width, c1.width, c2.width
	s0, s1, s2 := c0.storage.Dx()*w0, c1.storage.Dx()*w1, c2.storage.Dx()*w2
	b0 := ((gy-c0.storage.Min.Y)*c0.storage.Dx() + gx - c0.storage.Min.X) * w0
	b1 := ((gy-c1.storage.Min.Y)*c1.storage.Dx() + gx - c1.storage.Min.X) * w1
	b2 := ((gy-c2.storage.Min.Y)*c2.storage.Dx() + gx - c2.storage.Min.X) * w2
	lut0, lut1, lut2 := luts[0], luts[1], luts[2]
	if plan.alpha < 0 {
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				rRow := c0.data[b0+y*s0 : b0+y*s0+w*w0]
				gRow := c1.data[b1+y*s1 : b1+y*s1+w*w1]
				bRow := c2.data[b2+y*s2 : b2+y*s2+w*w2]
				out := dst[y*w*8 : (y+1)*w*8]
				_ = out[w*8-1]
				if w0 == 2 && w1 == 2 && w2 == 2 && p0 == 16 && p1 == 16 && p2 == 16 {
					_ = rRow[w*2-1]
					_ = gRow[w*2-1]
					_ = bRow[w*2-1]
					for x := range w {
						off := x * 8
						binary.BigEndian.PutUint16(out[off:], binary.LittleEndian.Uint16(rRow[x*2:]))
						binary.BigEndian.PutUint16(out[off+2:], binary.LittleEndian.Uint16(gRow[x*2:]))
						binary.BigEndian.PutUint16(out[off+4:], binary.LittleEndian.Uint16(bRow[x*2:]))
						out[off+6], out[off+7] = 0xff, 0xff
					}
					continue
				}
				if w0 == 2 && w1 == 2 && w2 == 2 && len(lut0) > 0 && len(lut1) > 0 && len(lut2) > 0 {
					m0, m1, m2 := len(lut0)-1, len(lut1)-1, len(lut2)-1
					_ = rRow[w*2-1]
					_ = gRow[w*2-1]
					_ = bRow[w*2-1]
					for x := range w {
						off := x * 8
						binary.BigEndian.PutUint16(out[off:], lut0[min(int(binary.LittleEndian.Uint16(rRow[x*2:])), m0)])
						binary.BigEndian.PutUint16(out[off+2:], lut1[min(int(binary.LittleEndian.Uint16(gRow[x*2:])), m1)])
						binary.BigEndian.PutUint16(out[off+4:], lut2[min(int(binary.LittleEndian.Uint16(bRow[x*2:])), m2)])
						out[off+6], out[off+7] = 0xff, 0xff
					}
					continue
				}
				for x := range w {
					off := x * 8
					binary.BigEndian.PutUint16(out[off:], scaleSample16(readRowUnsignedSample(rRow, w0, x), p0, lut0))
					binary.BigEndian.PutUint16(out[off+2:], scaleSample16(readRowUnsignedSample(gRow, w1, x), p1, lut1))
					binary.BigEndian.PutUint16(out[off+4:], scaleSample16(readRowUnsignedSample(bRow, w2, x), p2, lut2))
					out[off+6], out[off+7] = 0xff, 0xff
				}
			}
			return nil
		})
		return true, err
	}
	ca := &raster.components[plan.alpha]
	pa, wa := ca.info.Precision, ca.width
	sa := ca.storage.Dx() * wa
	ba := ((gy-ca.storage.Min.Y)*ca.storage.Dx() + gx - ca.storage.Min.X) * wa
	err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			rRow := c0.data[b0+y*s0 : b0+y*s0+w*w0]
			gRow := c1.data[b1+y*s1 : b1+y*s1+w*w1]
			bRow := c2.data[b2+y*s2 : b2+y*s2+w*w2]
			aRow := ca.data[ba+y*sa : ba+y*sa+w*wa]
			out := dst[y*w*8 : (y+1)*w*8]
			_ = out[w*8-1]
			for x := range w {
				r := scaleSample16(readRowUnsignedSample(rRow, w0, x), p0, lut0)
				g := scaleSample16(readRowUnsignedSample(gRow, w1, x), p1, lut1)
				b := scaleSample16(readRowUnsignedSample(bRow, w2, x), p2, lut2)
				a := scaleSample16(readRowUnsignedSample(aRow, wa, x), pa, alphaLUT)
				if plan.premultiplied {
					r = min(r, a)
					g = min(g, a)
					b = min(b, a)
				}
				off := x * 8
				binary.BigEndian.PutUint16(out[off:], r)
				binary.BigEndian.PutUint16(out[off+2:], g)
				binary.BigEndian.PutUint16(out[off+4:], b)
				binary.BigEndian.PutUint16(out[off+6:], a)
			}
		}
		return nil
	})
	return true, err
}

// syccQ16Pixel 使用Q16精确整数定点将单个8位sYCC像素转换为裁剪后的8位RGB三通道值
// 入参: y 亮度样本, cb 蓝差样本, cr 红差样本
// 返回: uint32 R通道, uint32 G通道, uint32 B通道
func syccQ16Pixel(y, cb, cr byte) (uint32, uint32, uint32) {
	yv := int32(y)<<16 + syccQ16Half
	dcb := int32(cb) - 128
	dcr := int32(cr) - 128
	r := clampByteInt32((yv + dcr*syccQ16CrR) >> 16)
	g := clampByteInt32((yv + dcb*syccQ16CbG + dcr*syccQ16CrG) >> 16)
	b := clampByteInt32((yv + dcb*syccQ16CbB) >> 16)
	return r, g, b
}

// renderFastSYCC 对无调色板非预乘sYCC图像执行按行特化并行渲染，8位路径使用Q16精确整数定点与SIMD加速
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, budget 查找表内存预算, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFastSYCC(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, budget uint64, workers int, pool *waveletPool) (bool, error) {
	if plan.space != ColorSYCC || plan.icc != nil || plan.premultiplied || len(raster.info.Mapping) != 0 || len(raster.info.Palette) != 0 {
		return false, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	if w == 0 || h == 0 {
		return true, ctx.Err()
	}
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	cbOff, crOff := plan.cbOffset, plan.crOffset
	minRows := max(16, colorParallelSamples/max(1, w))
	directAlpha8 := plan.alpha < 0
	var caDirect *Component
	if plan.alpha >= 0 {
		caDirect = &raster.components[plan.alpha]
		directAlpha8 = !plan.wide && plan.step == 1 && caDirect.info.Precision == 8 && caDirect.info.XStep == 1 && caDirect.info.YStep == 1 && caDirect.info.XOffset == 0 && caDirect.info.YOffset == 0 && plan.grid.In(caDirect.storage)
	}
	if !plan.wide && directAlpha8 && plan.step == 1 &&
		c0.info.Precision == 8 && c1.info.Precision == 8 && c2.info.Precision == 8 &&
		c0.info.XStep == 1 && c0.info.YStep == 1 && c0.info.XOffset == 0 && c0.info.YOffset == 0 &&
		c1.info.XStep == 1 && c1.info.YStep == 1 && c1.info.XOffset == 0 && c1.info.YOffset == 0 &&
		c2.info.XStep == 1 && c2.info.YStep == 1 && c2.info.XOffset == 0 && c2.info.YOffset == 0 &&
		plan.grid.In(c0.storage) && plan.grid.In(c1.storage) && plan.grid.In(c2.storage) {
		gx, gy := plan.grid.Min.X, plan.grid.Min.Y
		s0, b0 := c0.storage.Dx(), (gy-c0.storage.Min.Y)*c0.storage.Dx()+gx-c0.storage.Min.X
		s1, b1 := c1.storage.Dx(), (gy-c1.storage.Min.Y)*c1.storage.Dx()+gx-c1.storage.Min.X
		s2, b2 := c2.storage.Dx(), (gy-c2.storage.Min.Y)*c2.storage.Dx()+gx-c2.storage.Min.X
		if caDirect == nil {
			err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
				for y := start; y < end; y++ {
					if (y-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					yRow := c0.data[b0+y*s0 : b0+y*s0+w]
					cbRow := c1.data[b1+y*s1 : b1+y*s1+w]
					crRow := c2.data[b2+y*s2 : b2+y*s2+w]
					out := dst[y*w*4 : (y+1)*w*4]
					simdSYCC444ToRGBAOpaque(out, yRow, cbRow, crRow)
				}
				return nil
			})
			return true, err
		}
		sa, ba := caDirect.storage.Dx(), (gy-caDirect.storage.Min.Y)*caDirect.storage.Dx()+gx-caDirect.storage.Min.X
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				yRow := c0.data[b0+y*s0 : b0+y*s0+w]
				cbRow := c1.data[b1+y*s1 : b1+y*s1+w]
				crRow := c2.data[b2+y*s2 : b2+y*s2+w]
				aRow := caDirect.data[ba+y*sa : ba+y*sa+w]
				out := dst[y*w*4 : (y+1)*w*4]
				simdSYCC444ToRGBA(out, yRow, cbRow, crRow, aRow)
			}
			return nil
		})
		return true, err
	}
	if !plan.wide && directAlpha8 && plan.step == 1 &&
		c0.info.Precision == 8 && c1.info.Precision == 8 && c2.info.Precision == 8 &&
		c0.info.XStep == 1 && c0.info.YStep == 1 && c0.info.XOffset == 0 && c0.info.YOffset == 0 &&
		c1.info.XStep == 2 && c2.info.XStep == 2 && c1.info.YStep == c2.info.YStep && (c1.info.YStep == 1 || c1.info.YStep == 2) &&
		c1.info.XOffset == 0 && c1.info.YOffset == 0 && c2.info.XOffset == 0 && c2.info.YOffset == 0 &&
		plan.grid.In(c0.storage) {
		gx, gy := plan.grid.Min.X, plan.grid.Min.Y
		yShift := uint(c1.info.YStep - 1)
		s0, b0 := c0.storage.Dx(), (gy-c0.storage.Min.Y)*c0.storage.Dx()+gx-c0.storage.Min.X
		s1, s2 := c1.storage.Dx(), c2.storage.Dx()
		minX1, maxX1 := c1.storage.Min.X, c1.storage.Max.X-1
		minY1, maxY1 := c1.storage.Min.Y, c1.storage.Max.Y-1
		minX2, maxX2 := c2.storage.Min.X, c2.storage.Max.X-1
		minY2, maxY2 := c2.storage.Min.Y, c2.storage.Max.Y-1
		var sa, ba int
		if caDirect != nil {
			sa, ba = caDirect.storage.Dx(), (gy-caDirect.storage.Min.Y)*caDirect.storage.Dx()+gx-caDirect.storage.Min.X
		}
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				refY := gy + y
				cy1 := max(minY1, min(maxY1, refY>>yShift))
				cy2 := max(minY2, min(maxY2, refY>>yShift))
				yRow := c0.data[b0+y*s0 : b0+y*s0+w]
				cbRow := c1.data[(cy1-minY1)*s1 : (cy1-minY1+1)*s1]
				crRow := c2.data[(cy2-minY2)*s2 : (cy2-minY2+1)*s2]
				out := dst[y*w*4 : (y+1)*w*4]
				_ = out[w*4-1]
				_ = yRow[w-1]
				if caDirect == nil {
					x := 0
					if gx&1 != 0 {
						cx := gx >> 1
						cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
						crv := crRow[max(minX2, min(maxX2, cx))-minX2]
						rv, gv, bv := syccQ16Pixel(yRow[0], cbv, crv)
						binary.LittleEndian.PutUint32(out[0:], rv|gv<<8|bv<<16|0xff000000)
						x = 1
					}
					pairs := (w - x) >> 1
					if pairs > 0 {
						cx0 := (gx + x) >> 1
						cxLast := cx0 + pairs - 1
						if cx0 >= minX1 && cxLast <= maxX1 && cx0 >= minX2 && cxLast <= maxX2 {
							span := pairs * 2
							simdSYCC420ToRGBAOpaque(out[x*4:(x+span)*4], yRow[x:x+span], cbRow[cx0-minX1:cx0-minX1+pairs], crRow[cx0-minX2:cx0-minX2+pairs])
							x += span
						}
					}
					for ; x+1 < w; x += 2 {
						cx := (gx + x) >> 1
						cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
						crv := crRow[max(minX2, min(maxX2, cx))-minX2]
						dcb, dcr := int32(cbv)-128, int32(crv)-128
						rD := dcr * syccQ16CrR
						gD := dcb*syccQ16CbG + dcr*syccQ16CrG
						bD := dcb * syccQ16CbB
						y0 := int32(yRow[x])<<16 + syccQ16Half
						p0 := uint64(clampByteInt32((y0+rD)>>16)) | uint64(clampByteInt32((y0+gD)>>16))<<8 | uint64(clampByteInt32((y0+bD)>>16))<<16 | 0xff000000
						y1 := int32(yRow[x+1])<<16 + syccQ16Half
						p1 := uint64(clampByteInt32((y1+rD)>>16)) | uint64(clampByteInt32((y1+gD)>>16))<<8 | uint64(clampByteInt32((y1+bD)>>16))<<16 | 0xff000000
						binary.LittleEndian.PutUint64(out[x*4:], p0|p1<<32)
					}
					if x < w {
						cx := (gx + x) >> 1
						cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
						crv := crRow[max(minX2, min(maxX2, cx))-minX2]
						rv, gv, bv := syccQ16Pixel(yRow[x], cbv, crv)
						binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|0xff000000)
					}
					continue
				}
				aRow := caDirect.data[ba+y*sa : ba+y*sa+w]
				_ = aRow[w-1]
				x := 0
				if gx&1 != 0 {
					cx := gx >> 1
					cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
					crv := crRow[max(minX2, min(maxX2, cx))-minX2]
					rv, gv, bv := syccQ16Pixel(yRow[0], cbv, crv)
					binary.LittleEndian.PutUint32(out[0:], rv|gv<<8|bv<<16|uint32(aRow[0])<<24)
					x = 1
				}
				pairs := (w - x) >> 1
				if pairs > 0 {
					cx0 := (gx + x) >> 1
					cxLast := cx0 + pairs - 1
					if cx0 >= minX1 && cxLast <= maxX1 && cx0 >= minX2 && cxLast <= maxX2 {
						span := pairs * 2
						simdSYCC420ToRGBA(out[x*4:(x+span)*4], yRow[x:x+span], cbRow[cx0-minX1:cx0-minX1+pairs], crRow[cx0-minX2:cx0-minX2+pairs], aRow[x:x+span])
						x += span
					}
				}
				for ; x+1 < w; x += 2 {
					cx := (gx + x) >> 1
					cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
					crv := crRow[max(minX2, min(maxX2, cx))-minX2]
					dcb, dcr := int32(cbv)-128, int32(crv)-128
					rD := dcr * syccQ16CrR
					gD := dcb*syccQ16CbG + dcr*syccQ16CrG
					bD := dcb * syccQ16CbB
					y0 := int32(yRow[x])<<16 + syccQ16Half
					p0 := uint64(clampByteInt32((y0+rD)>>16)) | uint64(clampByteInt32((y0+gD)>>16))<<8 | uint64(clampByteInt32((y0+bD)>>16))<<16 | uint64(aRow[x])<<24
					y1 := int32(yRow[x+1])<<16 + syccQ16Half
					p1 := uint64(clampByteInt32((y1+rD)>>16)) | uint64(clampByteInt32((y1+gD)>>16))<<8 | uint64(clampByteInt32((y1+bD)>>16))<<16 | uint64(aRow[x+1])<<24
					binary.LittleEndian.PutUint64(out[x*4:], p0|p1<<32)
				}
				if x < w {
					cx := (gx + x) >> 1
					cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
					crv := crRow[max(minX2, min(maxX2, cx))-minX2]
					rv, gv, bv := syccQ16Pixel(yRow[x], cbv, crv)
					binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|uint32(aRow[x])<<24)
				}
			}
			return nil
		})
		return true, err
	}
	x0Map, ok := buildComponentXMap(c0, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	x1Map, ok := buildComponentXMap(c1, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	x2Map, ok := buildComponentXMap(c2, plan.grid, plan.step, &budget)
	if !ok {
		return false, nil
	}
	var ca *Component
	var xaMap []int
	var alphaLUT16 []uint16
	if plan.alpha >= 0 {
		ca = &raster.components[plan.alpha]
		xaMap, ok = buildComponentXMap(ca, plan.grid, plan.step, &budget)
		if !ok {
			return false, nil
		}
		if plan.wide {
			alphaLUT16 = makeScale16LUT(plan.alphaPrec, &budget)
		}
	}
	all8 := !plan.wide && c0.info.Precision == 8 && c1.info.Precision == 8 && c2.info.Precision == 8
	var alphaLUT8 *[256]byte
	if !plan.wide && ca != nil {
		alphaLUT8 = &scale8Tables[plan.alphaPrec]
	}
	inv0 := 1.0 / float64(int64(1)<<plan.precisions[0]-1)
	inv1 := 1.0 / float64(int64(1)<<plan.precisions[1]-1)
	inv2 := 1.0 / float64(int64(1)<<plan.precisions[2]-1)
	w0, w1, w2 := c0.width, c1.width, c2.width
	rowBytes0, rowBytes1, rowBytes2 := c0.storage.Dx()*w0, c1.storage.Dx()*w1, c2.storage.Dx()*w2
	var rowBytesA int
	if ca != nil {
		rowBytesA = ca.storage.Dx() * ca.width
	}
	err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			gy := (y + plan.grid.Min.Y) * plan.step
			off0 := componentRowOffset(c0, gy)
			off1 := componentRowOffset(c1, gy)
			off2 := componentRowOffset(c2, gy)
			row0 := c0.data[off0 : off0+rowBytes0]
			row1 := c1.data[off1 : off1+rowBytes1]
			row2 := c2.data[off2 : off2+rowBytes2]
			var rowA []byte
			if ca != nil {
				offA := componentRowOffset(ca, gy)
				rowA = ca.data[offA : offA+rowBytesA]
			}
			out := dst[y*w*plan.bytesPerPixel : (y+1)*w*plan.bytesPerPixel]
			_ = out[w*plan.bytesPerPixel-1]
			_ = x0Map[w-1]
			_ = x1Map[w-1]
			_ = x2Map[w-1]
			if all8 {
				if ca == nil {
					for x := range w {
						rv, gv, bv := syccQ16Pixel(row0[x0Map[x]], row1[x1Map[x]], row2[x2Map[x]])
						binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|0xff000000)
					}
					continue
				}
				_ = xaMap[w-1]
				for x := range w {
					rv, gv, bv := syccQ16Pixel(row0[x0Map[x]], row1[x1Map[x]], row2[x2Map[x]])
					av := uint32(alphaLUT8[rowA[xaMap[x]]])
					binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|av<<24)
				}
				continue
			}
			if !plan.wide {
				for x := range w {
					yv := float64(readRowUnsignedSample(row0, w0, x0Map[x])) * inv0
					cb := float64(readRowUnsignedSample(row1, w1, x1Map[x]))*inv1 - cbOff
					cr := float64(readRowUnsignedSample(row2, w2, x2Map[x]))*inv2 - crOff
					rv := syccQuant8(yv + syccCrR*cr)
					gv := syccQuant8(yv - syccCbG*cb - syccCrG*cr)
					bv := syccQuant8(yv + syccCbB*cb)
					av := uint32(255)
					if ca != nil {
						av = uint32(alphaLUT8[rowA[xaMap[x]]])
					}
					binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|av<<24)
				}
				continue
			}
			for x := range w {
				yv := float64(readRowUnsignedSample(row0, w0, x0Map[x])) * inv0
				cb := float64(readRowUnsignedSample(row1, w1, x1Map[x]))*inv1 - cbOff
				cr := float64(readRowUnsignedSample(row2, w2, x2Map[x]))*inv2 - crOff
				rv := syccQuant16(yv + syccCrR*cr)
				gv := syccQuant16(yv - syccCbG*cb - syccCrG*cr)
				bv := syccQuant16(yv + syccCbB*cb)
				av := uint16(65535)
				if ca != nil {
					av = scaleSample16(readRowUnsignedSample(rowA, ca.width, xaMap[x]), plan.alphaPrec, alphaLUT16)
				}
				off := x * 8
				binary.BigEndian.PutUint16(out[off:], rv)
				binary.BigEndian.PutUint16(out[off+2:], gv)
				binary.BigEndian.PutUint16(out[off+4:], bv)
				binary.BigEndian.PutUint16(out[off+6:], av)
			}
		}
		return nil
	})
	return true, err
}

// renderFastICC 对无调色板非预乘受限ICC图像执行按行特化并行渲染，使用输入整数查表与分段sRGB查表消除逐像素math.Pow
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, budget 查找表内存预算, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFastICC(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, budget uint64, workers int, pool *waveletPool) (bool, error) {
	if plan.icc == nil || plan.premultiplied || len(raster.info.Mapping) != 0 || len(raster.info.Palette) != 0 {
		return false, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	if w == 0 || h == 0 {
		return true, ctx.Err()
	}
	icc := plan.icc
	maxF := float64(255)
	if plan.wide {
		maxF = 65535
	}
	minRows := max(16, colorParallelSamples/max(1, w))
	var ca *Component
	var xaMap []int
	var alphaLUT16 []uint16
	alphaScale := int64(1)<<plan.alphaPrec - 1
	directAlpha := false
	if plan.alpha >= 0 {
		ca = &raster.components[plan.alpha]
		directAlpha = plan.step == 1 && ca.info.XStep == 1 && ca.info.YStep == 1 && ca.info.XOffset == 0 && ca.info.YOffset == 0 && plan.grid.In(ca.storage)
		if !directAlpha {
			var ok bool
			xaMap, ok = buildComponentXMap(ca, plan.grid, plan.step, &budget)
			if !ok {
				return false, nil
			}
		}
		if plan.wide {
			alphaLUT16 = makeScale16LUT(plan.alphaPrec, &budget)
		}
	}
	if plan.count == 1 {
		c0 := &raster.components[plan.colors[0]]
		direct0 := plan.step == 1 && c0.info.XStep == 1 && c0.info.YStep == 1 && c0.info.XOffset == 0 && c0.info.YOffset == 0 && plan.grid.In(c0.storage)
		var x0Map []int
		if !direct0 {
			var ok bool
			x0Map, ok = buildComponentXMap(c0, plan.grid, plan.step, &budget)
			if !ok {
				return false, nil
			}
		}
		p0, s0, w0 := plan.precisions[0], plan.signed[0], c0.width
		inv0 := 1.0 / float64(int64(1)<<p0-1)
		lut0 := icc.input[0]
		curve0 := icc.curves[0]
		rowBytes0 := c0.storage.Dx() * w0
		xShift0 := plan.grid.Min.X - c0.storage.Min.X
		var rowBytesA, xShiftA int
		if ca != nil {
			rowBytesA = ca.storage.Dx() * ca.width
			xShiftA = plan.grid.Min.X - ca.storage.Min.X
		}
		err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
			for y := start; y < end; y++ {
				if (y-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				gy := (y + plan.grid.Min.Y) * plan.step
				off0 := componentRowOffset(c0, gy)
				row0 := c0.data[off0 : off0+rowBytes0]
				var rowA []byte
				if ca != nil {
					offA := componentRowOffset(ca, gy)
					rowA = ca.data[offA : offA+rowBytesA]
				}
				out := dst[y*w*plan.bytesPerPixel : (y+1)*w*plan.bytesPerPixel]
				_ = out[w*plan.bytesPerPixel-1]
				for x := range w {
					col0 := xShift0 + x
					if !direct0 {
						col0 = x0Map[x]
					}
					v0 := readRowOffsetSample(row0, w0, col0, p0, s0)
					var lin float64
					if len(lut0) > 0 {
						lin = lut0[min(int(v0), len(lut0)-1)]
					} else {
						lin = curve0.value(float64(v0) * inv0)
					}
					q := srgbTransferQuant(lin, maxF)
					if ca == nil {
						if !plan.wide {
							out[x] = byte(q)
						} else {
							binary.BigEndian.PutUint16(out[x*2:], uint16(q))
						}
						continue
					}
					colA := xShiftA + x
					if !directAlpha {
						colA = xaMap[x]
					}
					if !plan.wide {
						a := int64(readRowUnsignedSample(rowA, ca.width, colA))
						if alphaScale != 255 {
							a = (a*255 + alphaScale/2) / alphaScale
						}
						binary.LittleEndian.PutUint32(out[x*4:], uint32(q)*0x00010101|uint32(a)<<24)
						continue
					}
					a := scaleSample16(readRowUnsignedSample(rowA, ca.width, colA), plan.alphaPrec, alphaLUT16)
					off := x * 8
					g16 := uint16(q)
					binary.BigEndian.PutUint16(out[off:], g16)
					binary.BigEndian.PutUint16(out[off+2:], g16)
					binary.BigEndian.PutUint16(out[off+4:], g16)
					binary.BigEndian.PutUint16(out[off+6:], a)
				}
			}
			return nil
		})
		return true, err
	}
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	direct0 := plan.step == 1 && c0.info.XStep == 1 && c0.info.YStep == 1 && c0.info.XOffset == 0 && c0.info.YOffset == 0 && plan.grid.In(c0.storage)
	direct1 := plan.step == 1 && c1.info.XStep == 1 && c1.info.YStep == 1 && c1.info.XOffset == 0 && c1.info.YOffset == 0 && plan.grid.In(c1.storage)
	direct2 := plan.step == 1 && c2.info.XStep == 1 && c2.info.YStep == 1 && c2.info.XOffset == 0 && c2.info.YOffset == 0 && plan.grid.In(c2.storage)
	var x0Map, x1Map, x2Map []int
	if !direct0 {
		var ok bool
		x0Map, ok = buildComponentXMap(c0, plan.grid, plan.step, &budget)
		if !ok {
			return false, nil
		}
	}
	if !direct1 {
		var ok bool
		x1Map, ok = buildComponentXMap(c1, plan.grid, plan.step, &budget)
		if !ok {
			return false, nil
		}
	}
	if !direct2 {
		var ok bool
		x2Map, ok = buildComponentXMap(c2, plan.grid, plan.step, &budget)
		if !ok {
			return false, nil
		}
	}
	p0, p1, p2 := plan.precisions[0], plan.precisions[1], plan.precisions[2]
	s0, s1, s2 := plan.signed[0], plan.signed[1], plan.signed[2]
	w0, w1, w2 := c0.width, c1.width, c2.width
	inv0 := 1.0 / float64(int64(1)<<p0-1)
	inv1 := 1.0 / float64(int64(1)<<p1-1)
	inv2 := 1.0 / float64(int64(1)<<p2-1)
	lut0, lut1, lut2 := icc.input[0], icc.input[1], icc.input[2]
	curve0, curve1, curve2 := icc.curves[0], icc.curves[1], icc.curves[2]
	m00, m01, m02 := icc.matrix[0][0], icc.matrix[0][1], icc.matrix[0][2]
	m10, m11, m12 := icc.matrix[1][0], icc.matrix[1][1], icc.matrix[1][2]
	m20, m21, m22 := icc.matrix[2][0], icc.matrix[2][1], icc.matrix[2][2]
	rowBytes0, rowBytes1, rowBytes2 := c0.storage.Dx()*w0, c1.storage.Dx()*w1, c2.storage.Dx()*w2
	xShift0, xShift1, xShift2 := plan.grid.Min.X-c0.storage.Min.X, plan.grid.Min.X-c1.storage.Min.X, plan.grid.Min.X-c2.storage.Min.X
	var rowBytesA, xShiftA int
	if ca != nil {
		rowBytesA = ca.storage.Dx() * ca.width
		xShiftA = plan.grid.Min.X - ca.storage.Min.X
	}
	fastDirectAll := direct0 && direct1 && direct2 && !s0 && !s1 && !s2 && len(lut0) > 0 && len(lut1) > 0 && len(lut2) > 0 && ca == nil
	err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
		for y := start; y < end; y++ {
			if (y-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			gy := (y + plan.grid.Min.Y) * plan.step
			off0 := componentRowOffset(c0, gy)
			off1 := componentRowOffset(c1, gy)
			off2 := componentRowOffset(c2, gy)
			row0 := c0.data[off0 : off0+rowBytes0]
			row1 := c1.data[off1 : off1+rowBytes1]
			row2 := c2.data[off2 : off2+rowBytes2]
			out := dst[y*w*plan.bytesPerPixel : (y+1)*w*plan.bytesPerPixel]
			_ = out[w*plan.bytesPerPixel-1]
			if fastDirectAll && !plan.wide && w0 == 1 && w1 == 1 && w2 == 1 {
				rRow := row0[xShift0 : xShift0+w]
				gRow := row1[xShift1 : xShift1+w]
				bRow := row2[xShift2 : xShift2+w]
				_ = rRow[w-1]
				_ = gRow[w-1]
				_ = bRow[w-1]
				m0, m1, m2 := len(lut0)-1, len(lut1)-1, len(lut2)-1
				for x, r8 := range rRow {
					lr := lut0[min(int(r8), m0)]
					lg := lut1[min(int(gRow[x]), m1)]
					lb := lut2[min(int(bRow[x]), m2)]
					rv := uint32(srgbTransferQuant(m00*lr+m01*lg+m02*lb, 255))
					gv := uint32(srgbTransferQuant(m10*lr+m11*lg+m12*lb, 255))
					bv := uint32(srgbTransferQuant(m20*lr+m21*lg+m22*lb, 255))
					binary.LittleEndian.PutUint32(out[x*4:], rv|gv<<8|bv<<16|0xff000000)
				}
				continue
			}
			if fastDirectAll && plan.wide && w0 == 2 && w1 == 2 && w2 == 2 {
				rRow := row0[xShift0*2 : (xShift0+w)*2]
				gRow := row1[xShift1*2 : (xShift1+w)*2]
				bRow := row2[xShift2*2 : (xShift2+w)*2]
				_ = rRow[w*2-1]
				_ = gRow[w*2-1]
				_ = bRow[w*2-1]
				m0, m1, m2 := len(lut0)-1, len(lut1)-1, len(lut2)-1
				for x := range w {
					lr := lut0[min(int(binary.LittleEndian.Uint16(rRow[x*2:])), m0)]
					lg := lut1[min(int(binary.LittleEndian.Uint16(gRow[x*2:])), m1)]
					lb := lut2[min(int(binary.LittleEndian.Uint16(bRow[x*2:])), m2)]
					off := x * 8
					binary.BigEndian.PutUint16(out[off:], uint16(srgbTransferQuant(m00*lr+m01*lg+m02*lb, 65535)))
					binary.BigEndian.PutUint16(out[off+2:], uint16(srgbTransferQuant(m10*lr+m11*lg+m12*lb, 65535)))
					binary.BigEndian.PutUint16(out[off+4:], uint16(srgbTransferQuant(m20*lr+m21*lg+m22*lb, 65535)))
					out[off+6], out[off+7] = 0xff, 0xff
				}
				continue
			}
			var rowA []byte
			if ca != nil {
				offA := componentRowOffset(ca, gy)
				rowA = ca.data[offA : offA+rowBytesA]
			}
			for x := range w {
				col0, col1, col2 := xShift0+x, xShift1+x, xShift2+x
				if !direct0 {
					col0 = x0Map[x]
				}
				if !direct1 {
					col1 = x1Map[x]
				}
				if !direct2 {
					col2 = x2Map[x]
				}
				v0 := readRowOffsetSample(row0, w0, col0, p0, s0)
				v1 := readRowOffsetSample(row1, w1, col1, p1, s1)
				v2 := readRowOffsetSample(row2, w2, col2, p2, s2)
				var lr, lg, lb float64
				if len(lut0) > 0 {
					lr = lut0[min(int(v0), len(lut0)-1)]
				} else {
					lr = curve0.value(float64(v0) * inv0)
				}
				if len(lut1) > 0 {
					lg = lut1[min(int(v1), len(lut1)-1)]
				} else {
					lg = curve1.value(float64(v1) * inv1)
				}
				if len(lut2) > 0 {
					lb = lut2[min(int(v2), len(lut2)-1)]
				} else {
					lb = curve2.value(float64(v2) * inv2)
				}
				qr := srgbTransferQuant(m00*lr+m01*lg+m02*lb, maxF)
				qg := srgbTransferQuant(m10*lr+m11*lg+m12*lb, maxF)
				qb := srgbTransferQuant(m20*lr+m21*lg+m22*lb, maxF)
				if !plan.wide {
					av := uint32(255)
					if ca != nil {
						colA := xShiftA + x
						if !directAlpha {
							colA = xaMap[x]
						}
						a := int64(readRowUnsignedSample(rowA, ca.width, colA))
						if alphaScale != 255 {
							a = (a*255 + alphaScale/2) / alphaScale
						}
						av = uint32(a)
					}
					binary.LittleEndian.PutUint32(out[x*4:], uint32(qr)|uint32(qg)<<8|uint32(qb)<<16|av<<24)
					continue
				}
				av := uint16(65535)
				if ca != nil {
					colA := xShiftA + x
					if !directAlpha {
						colA = xaMap[x]
					}
					av = scaleSample16(readRowUnsignedSample(rowA, ca.width, colA), plan.alphaPrec, alphaLUT16)
				}
				off := x * 8
				binary.BigEndian.PutUint16(out[off:], uint16(qr))
				binary.BigEndian.PutUint16(out[off+2:], uint16(qg))
				binary.BigEndian.PutUint16(out[off+4:], uint16(qb))
				binary.BigEndian.PutUint16(out[off+6:], av)
			}
		}
		return nil
	})
	return true, err
}

// displayStep 计算所有分量采样间隔的最大公约数，作为显示网格间隔
// 入参: info 图像信息
// 返回: int 显示网格间隔
func displayStep(info Info) int {
	step := 0
	for _, c := range info.Components {
		step = gcd(step, int(c.XStep))
		step = gcd(step, int(c.YStep))
	}
	return step
}

// displayGrid 将参考网格区域映射为显示网格区域
// 入参: bounds 参考网格边界, step 显示网格间隔
// 返回: image.Rectangle 显示网格边界
func displayGrid(bounds image.Rectangle, step int) image.Rectangle {
	return image.Rect(ceilDiv(bounds.Min.X, step), ceilDiv(bounds.Min.Y, step), ceilDiv(bounds.Max.X, step), ceilDiv(bounds.Max.Y, step))
}

// gcd 计算非负整数的最大公约数
// 入参: a 非负整数, b 非负整数
// 返回: int 最大公约数
func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// displayImage 按已校验的显示参数分配标准图像
// 入参: plan 显示参数
// 返回: image.Image 图像, []byte 像素存储
func displayImage(plan displayPlan) (image.Image, []byte) {
	b := image.Rect(0, 0, plan.grid.Dx(), plan.grid.Dy())
	switch plan.model {
	case color.GrayModel:
		m := image.NewGray(b)
		return m, m.Pix
	case color.Gray16Model:
		m := image.NewGray16(b)
		return m, m.Pix
	case color.RGBAModel:
		m := image.NewRGBA(b)
		return m, m.Pix
	case color.RGBA64Model:
		m := image.NewRGBA64(b)
		return m, m.Pix
	case color.NRGBA64Model:
		m := image.NewNRGBA64(b)
		return m, m.Pix
	default:
		m := image.NewNRGBA(b)
		return m, m.Pix
	}
}

// channelSample 按配准位置进行零阶保持采样，边缘使用最近有效样本
// 入参: raster 原始图像, channel 通道索引, x 参考网格横坐标, y 参考网格纵坐标
// 返回: int64 通道值, error 错误信息
func channelSample(raster *Raster, channel, x, y int) (int64, error) {
	mapping := ChannelMapping{Component: uint16(channel)}
	if len(raster.info.Mapping) > 0 {
		mapping = raster.info.Mapping[channel]
	}
	c := &raster.components[mapping.Component]
	x = max(c.storage.Min.X, min(c.storage.Max.X-1, registeredCoordinate(x, c.info.XStep, c.info.XOffset)))
	y = max(c.storage.Min.Y, min(c.storage.Max.Y-1, registeredCoordinate(y, c.info.YStep, c.info.YOffset)))
	value := c.sample(x, y)
	if mapping.Type == MappingPalette {
		column := raster.info.Palette[mapping.Column]
		if value < 0 || value >= int64(len(column.Values)) {
			return 0, FormatError("palette index out of range")
		}
		value = column.Values[value]
	}
	return value, nil
}

// displayPixel 转换并写入显示像素，按通道定义处理预乘或非预乘透明度
// 入参: dst 像素存储, raster 原始图像, plan 显示参数, x 参考网格横坐标, y 参考网格纵坐标
// 返回: error 错误信息
func displayPixel(dst []byte, raster *Raster, plan displayPlan, x, y int) error {
	maximum := int64(255)
	if plan.wide {
		maximum = 65535
	}
	values := [4]int64{0, 0, 0, maximum}
	alpha := float64(1)
	if plan.alpha >= 0 {
		value, err := channelSample(raster, plan.alpha, x, y)
		if err != nil {
			return err
		}
		scale := int64(1)<<plan.alphaPrec - 1
		values[3] = value
		if scale != maximum {
			values[3] = (value*maximum + scale/2) / scale
		}
		alpha = float64(value) / float64(scale)
	}
	var normalized [3]float64
	for i := range plan.count {
		value, err := channelSample(raster, plan.colors[i], x, y)
		if err != nil {
			return err
		}
		precision := plan.precisions[i]
		scale := int64(1)<<precision - 1
		if plan.signed[i] {
			value += int64(1) << (precision - 1)
		}
		values[i] = value
		if scale != maximum {
			values[i] = (value*maximum + scale/2) / scale
		}
		normalized[i] = float64(value) / float64(scale)
	}
	if plan.count == 1 {
		values[1], values[2] = values[0], values[0]
	}
	if plan.space == ColorSYCC || plan.icc != nil {
		if plan.icc != nil {
			if plan.premultiplied && alpha > 0 {
				for i := range plan.count {
					normalized[i] /= alpha
				}
			}
			scale := float64(maximum)
			if plan.premultiplied {
				scale *= alpha
			}
			q := plan.icc.convertQuant(normalized, scale)
			values[0], values[1], values[2] = q[0], q[1], q[2]
		} else if !plan.wide && !plan.premultiplied && plan.precisions == [3]uint8{8, 8, 8} {
			rv, gv, bv := syccQ16Pixel(byte(values[0]), byte(values[1]), byte(values[2]))
			values[0], values[1], values[2] = int64(rv), int64(gv), int64(bv)
		} else {
			yv, cb, cr := normalized[0], normalized[1]-plan.cbOffset, normalized[2]-plan.crOffset
			if plan.premultiplied {
				if alpha > 0 {
					yv /= alpha
					cb /= alpha
					cr /= alpha
				} else {
					yv, cb, cr = 0, 0, 0
				}
			}
			rgb := [3]float64{yv + syccCrR*cr, yv - syccCbG*cb - syccCrG*cr, yv + syccCbB*cb}
			for i, value := range rgb {
				value = max(0, min(1, value)) * float64(maximum)
				if plan.premultiplied {
					value *= alpha
				}
				values[i] = int64(math.Floor(value + 0.5))
			}
		}
	}
	if plan.premultiplied {
		values[0] = min(values[0], values[3])
		values[1] = min(values[1], values[3])
		values[2] = min(values[2], values[3])
	}
	count := 4
	if plan.alpha < 0 && plan.count == 1 {
		count = 1
	}
	for i, value := range values[:count] {
		if plan.wide {
			binary.BigEndian.PutUint16(dst[2*i:], uint16(value))
		} else {
			dst[i] = byte(value)
		}
	}
	return nil
}

// displaySampleBounds 计算目标区域及其显示所需的分量样本范围
// 入参: region 目标区域, extent 完整图像的参考网格边界, spec 分量信息, step 显示网格间隔
// 返回: image.Rectangle 分量存储范围
func displaySampleBounds(region, extent image.Rectangle, spec ComponentInfo, step int) image.Rectangle {
	bounds := componentBounds(region, spec)
	full := componentBounds(extent, spec)
	grid := displayGrid(region, step)
	if full.Empty() || grid.Empty() || region == extent {
		return bounds
	}
	x0 := max(full.Min.X, min(full.Max.X-1, registeredCoordinate(grid.Min.X*step, spec.XStep, spec.XOffset)))
	y0 := max(full.Min.Y, min(full.Max.Y-1, registeredCoordinate(grid.Min.Y*step, spec.YStep, spec.YOffset)))
	x1 := max(full.Min.X, min(full.Max.X-1, registeredCoordinate((grid.Max.X-1)*step, spec.XStep, spec.XOffset)))
	y1 := max(full.Min.Y, min(full.Max.Y-1, registeredCoordinate((grid.Max.Y-1)*step, spec.YStep, spec.YOffset)))
	return bounds.Union(image.Rect(x0, y0, x1+1, y1+1))
}

// canDirectDisplay 判断图像显示计划是否满足Direct-to-Image融合输出条件
// 入参: info 降分辨率后的图像信息, plan 显示参数
// 返回: bool 是否可直接按瓦片写入目标标准图像
func canDirectDisplay(info Info, plan displayPlan) bool {
	if plan.wide || plan.icc != nil || plan.step != 1 || len(info.Mapping) != 0 || len(info.Palette) != 0 {
		return false
	}
	if plan.space != ColorGray && plan.space != ColorSRGB && (plan.space != ColorSYCC || plan.premultiplied) {
		return false
	}
	expected := plan.count
	if plan.alpha >= 0 {
		expected++
	}
	if len(info.Components) != expected {
		return false
	}
	for i := range plan.count {
		if plan.colors[i] != i {
			return false
		}
	}
	if plan.alpha >= 0 && plan.alpha != plan.count {
		return false
	}
	for _, c := range info.Components {
		if c.Precision != 8 || c.Signed || c.XStep != 1 || c.YStep != 1 || c.XOffset != 0 || c.YOffset != 0 {
			return false
		}
	}
	return true
}

// sameSampleKind 判断多分量样本缓冲是否具有相同的边界与底层元素类型
// 入参: samples 瓦片样本切片
// 返回: bool 是否同构可单趟打包
func sameSampleKind(samples []tileSamples) bool {
	if len(samples) < 2 {
		return true
	}
	b0 := samples[0].bounds
	i32 := samples[0].int32s != nil
	f32 := samples[0].float32s != nil
	i64 := samples[0].integers != nil
	f64 := samples[0].floats != nil
	for i := 1; i < len(samples); i++ {
		if samples[i].bounds != b0 || (samples[i].int32s != nil) != i32 || (samples[i].float32s != nil) != f32 || (samples[i].integers != nil) != i64 || (samples[i].floats != nil) != f64 {
			return false
		}
	}
	return true
}

// storeDirectGrayAlpha 将8位带透明灰度图像的亮度与透明两分量单趟融合写入RGBA/NRGBA缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, graySrc 灰度样本, alphaSrc 透明样本, workers 并发上限
// 返回: error 错误信息
func storeDirectGrayAlpha(ctx context.Context, pool *waveletPool, target *directDisplayTarget, graySrc, alphaSrc tileSamples, workers int) error {
	bounds := graySrc.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	gStride, aStride := graySrc.bounds.Dx(), alphaSrc.bounds.Dx()
	gxShift := bounds.Min.X - graySrc.bounds.Min.X
	axShift := bounds.Min.X - alphaSrc.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var gBuf, aBuf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			y := yMin + dy
			gRowOff := (y-graySrc.bounds.Min.Y)*gStride + gxShift
			aRowOff := (y-alphaSrc.bounds.Min.Y)*aStride + axShift
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			for x := 0; x < width; x += len(gBuf) {
				n := min(len(gBuf), width-x)
				sampleToU8Chunk(gBuf[:n], graySrc, gRowOff+x, n)
				sampleToU8Chunk(aBuf[:n], alphaSrc, aRowOff+x, n)
				out := target.pix[dstRowOff+x*4 : dstRowOff+(x+n)*4]
				_ = out[n*4-1]
				i := 0
				if target.plan.premultiplied {
					for ; i+2 <= n; i += 2 {
						a0, a1 := aBuf[i], aBuf[i+1]
						g0, g1 := min(gBuf[i], a0), min(gBuf[i+1], a1)
						p0 := uint64(g0)*0x00010101 | uint64(a0)<<24
						p1 := uint64(g1)*0x00010101 | uint64(a1)<<24
						binary.LittleEndian.PutUint64(out[i*4:], p0|p1<<32)
					}
					if i < n {
						a0 := aBuf[i]
						binary.LittleEndian.PutUint32(out[i*4:], uint32(min(gBuf[i], a0))*0x00010101|uint32(a0)<<24)
					}
					continue
				}
				for ; i+2 <= n; i += 2 {
					p0 := uint64(gBuf[i])*0x00010101 | uint64(aBuf[i])<<24
					p1 := uint64(gBuf[i+1])*0x00010101 | uint64(aBuf[i+1])<<24
					binary.LittleEndian.PutUint64(out[i*4:], p0|p1<<32)
				}
				if i < n {
					binary.LittleEndian.PutUint32(out[i*4:], uint32(gBuf[i])*0x00010101|uint32(aBuf[i])<<24)
				}
			}
		}
		return nil
	})
}

// sampleToU8Chunk 将单分量样本行片段裁剪偏移转换为8位无符号字节块
// 入参: dst 目标字节切片, src 分量样本, off 起始样本偏移, n 转换元素数
func sampleToU8Chunk(dst []byte, src tileSamples, off, n int) {
	if src.int32s != nil {
		simdStoreComponentI32ToU8(dst, src.int32s[off:off+n], -128, 127, 128)
		return
	}
	if src.float32s != nil {
		simdStoreComponentF32ToU8(dst, src.float32s[off:off+n], 0, 255, 128, 0, 0)
		return
	}
	if src.integers != nil {
		s := src.integers[off : off+n]
		_ = dst[n-1]
		for i, v := range s {
			dst[i] = clampSample8I64(v)
		}
		return
	}
	s := src.floats[off : off+n]
	_ = dst[n-1]
	for i, v := range s {
		dst[i] = clampSample8F64(v)
	}
}

// clampSample8I32 将8位无符号偏置int32样本恢复直流偏移并裁剪为字节
// 入参: v 样本值
// 返回: byte 8位像素值
func clampSample8I32(v int32) byte {
	v += 128
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return byte(v)
}

// clampSample8I64 将8位无符号偏置int64样本恢复直流偏移并裁剪为字节
// 入参: v 样本值
// 返回: byte 8位像素值
func clampSample8I64(v int64) byte {
	v += 128
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return byte(v)
}

// clampSample8F32 将8位无符号偏置float32样本恢复直流偏移、裁剪并四舍五入为字节
// 入参: v 样本值
// 返回: byte 8位像素值
func clampSample8F32(v float32) byte {
	val := v + 128
	if val <= 0 {
		return 0
	}
	if val >= 255 {
		return 255
	}
	return byte(int32(val + 0.5))
}

// clampSample8F64 将8位无符号偏置float64样本恢复直流偏移、裁剪并四舍五入为字节
// 入参: v 样本值
// 返回: byte 8位像素值
func clampSample8F64(v float64) byte {
	val := v + 128
	if val <= 0 {
		return 0
	}
	if val >= 255 {
		return 255
	}
	return byte(int64(val + 0.5))
}

// storeDirectGray 将8位灰度瓦片样本直接融合写入*image.Gray像素缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source 瓦片样本, workers 并发上限
// 返回: error 错误信息
func storeDirectGray(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, workers int) error {
	bounds := source.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	srcStride := source.bounds.Dx()
	xShiftSrc := bounds.Min.X - source.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstOff := (dstBaseY+dy)*target.stride + dstBaseX
			dstRow := target.pix[dstOff : dstOff+width]
			_ = dstRow[width-1]
			if source.int32s != nil {
				simdStoreComponentI32ToU8(dstRow, source.int32s[srcOff:srcOff+width], -128, 127, 128)
			} else if source.float32s != nil {
				simdStoreComponentF32ToU8(dstRow, source.float32s[srcOff:srcOff+width], 0, 255, 128, 0, 0)
			} else if source.integers != nil {
				srcRow := source.integers[srcOff : srcOff+width]
				for i, v := range srcRow {
					dstRow[i] = clampSample8I64(v)
				}
			} else {
				srcRow := source.floats[srcOff : srcOff+width]
				for i, v := range srcRow {
					dstRow[i] = clampSample8F64(v)
				}
			}
		}
		return nil
	})
}

// storeDirectGrayAlphaColor 将8位带透明灰度图像的亮度分量直接写入RGBA/NRGBA缓冲的RGB三字节
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source 瓦片样本, workers 并发上限
// 返回: error 错误信息
func storeDirectGrayAlphaColor(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, workers int) error {
	bounds := source.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	srcStride := source.bounds.Dx()
	xShiftSrc := bounds.Min.X - source.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			dstRow := target.pix[dstOff : dstOff+width*4]
			_ = dstRow[width*4-1]
			if source.int32s != nil {
				srcRow := source.int32s[srcOff : srcOff+width]
				for i, v := range srcRow {
					binary.LittleEndian.PutUint32(dstRow[i*4:], uint32(clampSample8I32(v))*0x00010101)
				}
			} else if source.float32s != nil {
				srcRow := source.float32s[srcOff : srcOff+width]
				for i, v := range srcRow {
					binary.LittleEndian.PutUint32(dstRow[i*4:], uint32(clampSample8F32(v))*0x00010101)
				}
			} else if source.integers != nil {
				srcRow := source.integers[srcOff : srcOff+width]
				for i, v := range srcRow {
					binary.LittleEndian.PutUint32(dstRow[i*4:], uint32(clampSample8I64(v))*0x00010101)
				}
			} else {
				srcRow := source.floats[srcOff : srcOff+width]
				for i, v := range srcRow {
					binary.LittleEndian.PutUint32(dstRow[i*4:], uint32(clampSample8F64(v))*0x00010101)
				}
			}
		}
		return nil
	})
}

// storeDirectChannel 将单个8位瓦片分量写入RGBA/NRGBA缓冲的指定通道，可选同时填充不透明Alpha
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source 瓦片样本, channel 通道字节偏移, fillOpaque 是否同时置A为255, workers 并发上限
// 返回: error 错误信息
func storeDirectChannel(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, channel int, fillOpaque bool, workers int) error {
	bounds := source.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	srcStride := source.bounds.Dx()
	xShiftSrc := bounds.Min.X - source.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			dstRow := target.pix[dstOff : dstOff+width*4]
			_ = dstRow[width*4-1]
			if source.int32s != nil {
				srcRow := source.int32s[srcOff : srcOff+width]
				if fillOpaque {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8I32(v)
						dstRow[i*4+3] = 0xff
					}
				} else {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8I32(v)
					}
				}
			} else if source.float32s != nil {
				srcRow := source.float32s[srcOff : srcOff+width]
				if fillOpaque {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8F32(v)
						dstRow[i*4+3] = 0xff
					}
				} else {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8F32(v)
					}
				}
			} else if source.integers != nil {
				srcRow := source.integers[srcOff : srcOff+width]
				if fillOpaque {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8I64(v)
						dstRow[i*4+3] = 0xff
					}
				} else {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8I64(v)
					}
				}
			} else {
				srcRow := source.floats[srcOff : srcOff+width]
				if fillOpaque {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8F64(v)
						dstRow[i*4+3] = 0xff
					}
				} else {
					for i, v := range srcRow {
						dstRow[i*4+channel] = clampSample8F64(v)
					}
				}
			}
			if channel == 3 && target.plan.premultiplied {
				clampPremultipliedRGBA8(dstRow)
			}
		}
		return nil
	})
}

// storeDirectRGBAMCT 单趟融合执行RCT/ICT逆变换、裁剪与8位3/4分量RGBA/NRGBA打包直出，零中间回写
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, samples 3或4分量瓦片样本, hasAlpha 是否含Alpha分量, reversible 是否可逆RCT, workers 并发上限
// 返回: error 错误信息
func storeDirectRGBAMCT(ctx context.Context, pool *waveletPool, target *directDisplayTarget, samples []tileSamples, hasAlpha, reversible bool, workers int) error {
	s0, s1, s2 := samples[0], samples[1], samples[2]
	if s0.bounds != s1.bounds || s0.bounds != s2.bounds {
		return FormatError("component transform dimensions")
	}
	if reversible {
		if (s0.int32s != nil && (len(s0.int32s) != len(s1.int32s) || len(s0.int32s) != len(s2.int32s))) ||
			(s0.integers != nil && (len(s0.integers) != len(s1.integers) || len(s0.integers) != len(s2.integers))) {
			return FormatError("component transform dimensions")
		}
	} else if (s0.float32s != nil && (len(s0.float32s) != len(s1.float32s) || len(s0.float32s) != len(s2.float32s))) ||
		(s0.floats != nil && (len(s0.floats) != len(s1.floats) || len(s0.floats) != len(s2.floats))) {
		return FormatError("component transform dimensions")
	}
	bounds := s0.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	srcStride := s0.bounds.Dx()
	xShiftSrc := bounds.Min.X - s0.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	pure := !(reversible && s0.integers != nil)
	premul := hasAlpha && target.plan.premultiplied
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, pure, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcOff := (yMin+dy-s0.bounds.Min.Y)*srcStride + xShiftSrc
			dstOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			dstRow := target.pix[dstOff : dstOff+width*4]
			if reversible {
				if s0.int32s != nil {
					if hasAlpha {
						simdRCTPackI32ToRGBA(dstRow, s0.int32s[srcOff:srcOff+width], s1.int32s[srcOff:srcOff+width], s2.int32s[srcOff:srcOff+width], samples[3].int32s[srcOff:srcOff+width])
						if premul {
							clampPremultipliedRGBA8(dstRow)
						}
					} else {
						simdRCTPackI32ToRGBAOpaque(dstRow, s0.int32s[srcOff:srcOff+width], s1.int32s[srcOff:srcOff+width], s2.int32s[srcOff:srcOff+width])
					}
					continue
				}
				_ = dstRow[width*4-1]
				yRow := s0.integers[srcOff : srcOff+width]
				cbRow := s1.integers[srcOff : srcOff+width]
				crRow := s2.integers[srcOff : srcOff+width]
				_ = cbRow[width-1]
				_ = crRow[width-1]
				if hasAlpha {
					aRow := samples[3].integers[srcOff : srcOff+width]
					_ = aRow[width-1]
					for i, a := range yRow {
						b, c := cbRow[i], crRow[i]
						if a < -1<<60 || a > 1<<60 || b < -1<<60 || b > 1<<60 || c < -1<<60 || c > 1<<60 {
							return FormatError("component transform arithmetic range")
						}
						g := a - ((b + c) >> 2)
						rv, gv, bv, av := clampSample8I64(c+g), clampSample8I64(g), clampSample8I64(b+g), clampSample8I64(aRow[i])
						if premul {
							rv, gv, bv = min(rv, av), min(gv, av), min(bv, av)
						}
						p := uint32(rv) | uint32(gv)<<8 | uint32(bv)<<16 | uint32(av)<<24
						binary.LittleEndian.PutUint32(dstRow[i*4:], p)
					}
					continue
				}
				for i, a := range yRow {
					b, c := cbRow[i], crRow[i]
					if a < -1<<60 || a > 1<<60 || b < -1<<60 || b > 1<<60 || c < -1<<60 || c > 1<<60 {
						return FormatError("component transform arithmetic range")
					}
					g := a - ((b + c) >> 2)
					p := uint32(clampSample8I64(c+g)) | uint32(clampSample8I64(g))<<8 | uint32(clampSample8I64(b+g))<<16 | 0xff000000
					binary.LittleEndian.PutUint32(dstRow[i*4:], p)
				}
				continue
			}
			if s0.float32s != nil {
				if hasAlpha {
					simdICTPackF32ToRGBA(dstRow, s0.float32s[srcOff:srcOff+width], s1.float32s[srcOff:srcOff+width], s2.float32s[srcOff:srcOff+width], samples[3].float32s[srcOff:srcOff+width])
					if premul {
						clampPremultipliedRGBA8(dstRow)
					}
				} else {
					simdICTPackF32ToRGBAOpaque(dstRow, s0.float32s[srcOff:srcOff+width], s1.float32s[srcOff:srcOff+width], s2.float32s[srcOff:srcOff+width])
				}
				continue
			}
			_ = dstRow[width*4-1]
			yRow := s0.floats[srcOff : srcOff+width]
			cbRow := s1.floats[srcOff : srcOff+width]
			crRow := s2.floats[srcOff : srcOff+width]
			_ = cbRow[width-1]
			_ = crRow[width-1]
			if hasAlpha {
				aRow := samples[3].floats[srcOff : srcOff+width]
				_ = aRow[width-1]
				for i, a := range yRow {
					b, c := cbRow[i], crRow[i]
					r := a + 1.402*c
					g := a - 0.34413*b - 0.71414*c
					bl := a + 1.772*b
					rv, gv, bv, av := clampSample8F64(r), clampSample8F64(g), clampSample8F64(bl), clampSample8F64(aRow[i])
					if premul {
						rv, gv, bv = min(rv, av), min(gv, av), min(bv, av)
					}
					p := uint32(rv) | uint32(gv)<<8 | uint32(bv)<<16 | uint32(av)<<24
					binary.LittleEndian.PutUint32(dstRow[i*4:], p)
				}
				continue
			}
			for i, a := range yRow {
				b, c := cbRow[i], crRow[i]
				r := a + 1.402*c
				g := a - 0.34413*b - 0.71414*c
				bl := a + 1.772*b
				p := uint32(clampSample8F64(r)) | uint32(clampSample8F64(g))<<8 | uint32(clampSample8F64(bl))<<16 | 0xff000000
				binary.LittleEndian.PutUint32(dstRow[i*4:], p)
			}
		}
		return nil
	})
}

// storeDirectRGBA 将无分量变换的3或4分量8位sRGB瓦片样本通过SIMD单趟融合写入RGBA/NRGBA缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, samples 3或4分量瓦片样本, hasAlpha 是否含Alpha分量, workers 并发上限
// 返回: error 错误信息
func storeDirectRGBA(ctx context.Context, pool *waveletPool, target *directDisplayTarget, samples []tileSamples, hasAlpha bool, workers int) error {
	s0, s1, s2 := samples[0], samples[1], samples[2]
	bounds := s0.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	srcStride := s0.bounds.Dx()
	xShiftSrc := bounds.Min.X - s0.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	premul := hasAlpha && target.plan.premultiplied
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcOff := (yMin+dy-s0.bounds.Min.Y)*srcStride + xShiftSrc
			dstOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			dstRow := target.pix[dstOff : dstOff+width*4]
			if s0.int32s != nil {
				if hasAlpha {
					simdPackRGBAI32ToRGBA(dstRow, s0.int32s[srcOff:srcOff+width], s1.int32s[srcOff:srcOff+width], s2.int32s[srcOff:srcOff+width], samples[3].int32s[srcOff:srcOff+width])
					if premul {
						clampPremultipliedRGBA8(dstRow)
					}
				} else {
					simdPackRGBI32ToRGBAOpaque(dstRow, s0.int32s[srcOff:srcOff+width], s1.int32s[srcOff:srcOff+width], s2.int32s[srcOff:srcOff+width])
				}
				continue
			}
			if s0.float32s != nil {
				if hasAlpha {
					simdPackRGBAF32ToRGBA(dstRow, s0.float32s[srcOff:srcOff+width], s1.float32s[srcOff:srcOff+width], s2.float32s[srcOff:srcOff+width], samples[3].float32s[srcOff:srcOff+width])
					if premul {
						clampPremultipliedRGBA8(dstRow)
					}
				} else {
					simdPackRGBF32ToRGBAOpaque(dstRow, s0.float32s[srcOff:srcOff+width], s1.float32s[srcOff:srcOff+width], s2.float32s[srcOff:srcOff+width])
				}
				continue
			}
			_ = dstRow[width*4-1]
			if s0.integers != nil {
				rRow := s0.integers[srcOff : srcOff+width]
				gRow := s1.integers[srcOff : srcOff+width]
				bRow := s2.integers[srcOff : srcOff+width]
				_ = gRow[width-1]
				_ = bRow[width-1]
				if hasAlpha {
					aRow := samples[3].integers[srcOff : srcOff+width]
					_ = aRow[width-1]
					for i, rv := range rRow {
						r8, g8, b8, a8 := clampSample8I64(rv), clampSample8I64(gRow[i]), clampSample8I64(bRow[i]), clampSample8I64(aRow[i])
						if premul {
							r8, g8, b8 = min(r8, a8), min(g8, a8), min(b8, a8)
						}
						p := uint32(r8) | uint32(g8)<<8 | uint32(b8)<<16 | uint32(a8)<<24
						binary.LittleEndian.PutUint32(dstRow[i*4:], p)
					}
					continue
				}
				for i, rv := range rRow {
					p := uint32(clampSample8I64(rv)) | uint32(clampSample8I64(gRow[i]))<<8 | uint32(clampSample8I64(bRow[i]))<<16 | 0xff000000
					binary.LittleEndian.PutUint32(dstRow[i*4:], p)
				}
				continue
			}
			rRow := s0.floats[srcOff : srcOff+width]
			gRow := s1.floats[srcOff : srcOff+width]
			bRow := s2.floats[srcOff : srcOff+width]
			_ = gRow[width-1]
			_ = bRow[width-1]
			if hasAlpha {
				aRow := samples[3].floats[srcOff : srcOff+width]
				_ = aRow[width-1]
				for i, rv := range rRow {
					r8, g8, b8, a8 := clampSample8F64(rv), clampSample8F64(gRow[i]), clampSample8F64(bRow[i]), clampSample8F64(aRow[i])
					if premul {
						r8, g8, b8 = min(r8, a8), min(g8, a8), min(b8, a8)
					}
					p := uint32(r8) | uint32(g8)<<8 | uint32(b8)<<16 | uint32(a8)<<24
					binary.LittleEndian.PutUint32(dstRow[i*4:], p)
				}
				continue
			}
			for i, rv := range rRow {
				p := uint32(clampSample8F64(rv)) | uint32(clampSample8F64(gRow[i]))<<8 | uint32(clampSample8F64(bRow[i]))<<16 | 0xff000000
				binary.LittleEndian.PutUint32(dstRow[i*4:], p)
			}
		}
		return nil
	})
}

// storeDirectSYCC 将3或4分量8位sYCC瓦片样本（支持可选MCT与Alpha）通过L1块SIMD单趟融合写入RGBA/NRGBA缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, samples 3或4分量瓦片样本, hasAlpha 是否含Alpha分量, mct 是否启用分量变换, reversible 是否可逆RCT, workers 并发上限
// 返回: error 错误信息
func storeDirectSYCC(ctx context.Context, pool *waveletPool, target *directDisplayTarget, samples []tileSamples, hasAlpha, mct, reversible bool, workers int) error {
	s0, s1, s2 := samples[0], samples[1], samples[2]
	if mct {
		if s0.bounds != s1.bounds || s0.bounds != s2.bounds {
			return FormatError("component transform dimensions")
		}
		if reversible {
			if (s0.int32s != nil && (len(s0.int32s) != len(s1.int32s) || len(s0.int32s) != len(s2.int32s))) ||
				(s0.integers != nil && (len(s0.integers) != len(s1.integers) || len(s0.integers) != len(s2.integers))) {
				return FormatError("component transform dimensions")
			}
		} else if (s0.float32s != nil && (len(s0.float32s) != len(s1.float32s) || len(s0.float32s) != len(s2.float32s))) ||
			(s0.floats != nil && (len(s0.floats) != len(s1.floats) || len(s0.floats) != len(s2.floats))) {
			return FormatError("component transform dimensions")
		}
	}
	bounds := s0.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	srcStride := s0.bounds.Dx()
	xShiftSrc := bounds.Min.X - s0.bounds.Min.X
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	pure := !(mct && reversible && s0.integers != nil)
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, pure, func(wctx context.Context, start, end int) error {
		var yBuf, cbBuf, crBuf, aBuf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-s0.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			for x := 0; x < width; x += len(yBuf) {
				n := min(len(yBuf), width-x)
				off := srcRowOff + x
				if mct {
					if reversible {
						if s0.int32s != nil {
							simdRCTStoreU8(yBuf[:n], cbBuf[:n], crBuf[:n], s0.int32s[off:off+n], s1.int32s[off:off+n], s2.int32s[off:off+n], -128, 127, 128)
						} else {
							p0, p1, p2 := s0.integers[off:off+n], s1.integers[off:off+n], s2.integers[off:off+n]
							for i := range n {
								a, b, c := p0[i], p1[i], p2[i]
								if a < -1<<60 || a > 1<<60 || b < -1<<60 || b > 1<<60 || c < -1<<60 || c > 1<<60 {
									return FormatError("component transform arithmetic range")
								}
								g := a - ((b + c) >> 2)
								yBuf[i] = clampSample8I64(c + g)
								cbBuf[i] = clampSample8I64(g)
								crBuf[i] = clampSample8I64(b + g)
							}
						}
					} else if s0.float32s != nil {
						simdICTStoreU8(yBuf[:n], cbBuf[:n], crBuf[:n], s0.float32s[off:off+n], s1.float32s[off:off+n], s2.float32s[off:off+n], 0, 255, 128, 0, 0)
					} else {
						p0, p1, p2 := s0.floats[off:off+n], s1.floats[off:off+n], s2.floats[off:off+n]
						for i := range n {
							a, b, c := p0[i], p1[i], p2[i]
							yBuf[i] = clampSample8F64(a + 1.402*c)
							cbBuf[i] = clampSample8F64(a - 0.34413*b - 0.71414*c)
							crBuf[i] = clampSample8F64(a + 1.772*b)
						}
					}
				} else {
					sampleToU8Chunk(yBuf[:n], s0, off, n)
					sampleToU8Chunk(cbBuf[:n], s1, off, n)
					sampleToU8Chunk(crBuf[:n], s2, off, n)
				}
				if hasAlpha {
					sampleToU8Chunk(aBuf[:n], samples[3], off, n)
					simdSYCC444ToRGBA(target.pix[dstRowOff+x*4:dstRowOff+(x+n)*4], yBuf[:n], cbBuf[:n], crBuf[:n], aBuf[:n])
				} else {
					simdSYCC444ToRGBAOpaque(target.pix[dstRowOff+x*4:dstRowOff+(x+n)*4], yBuf[:n], cbBuf[:n], crBuf[:n])
				}
			}
		}
		return nil
	})
}

// convertDirectSYCCInPlace 对目标缓冲中已就位的8位sYCC瓦片区域就地执行Q16定点sYCC到sRGB转换，保留Alpha字节
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, bounds 瓦片有效区域, workers 并发上限
// 返回: error 错误信息
func convertDirectSYCCInPlace(ctx context.Context, pool *waveletPool, target *directDisplayTarget, bounds image.Rectangle, workers int) error {
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			dstOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			simdSYCCRGBAInPlace(target.pix[dstOff : dstOff+width*4])
		}
		return nil
	})
}

// makeSRGBTransferTables 构造三段线性插值查表，全区间插值误差低于srgbLUTErrBound
// 返回: srgbTransferTables 分段查表
func makeSRGBTransferTables() srgbTransferTables {
	var t srgbTransferTables
	for i := range t.seg1 {
		x := srgbLinearCut + (srgbSeg1End-srgbLinearCut)*float64(i)/float64(srgbSeg1Steps)
		t.seg1[i] = 1.055*math.Pow(x, 1/2.4) - 0.055
	}
	for i := range t.seg2 {
		x := srgbSeg1End + (srgbSeg2End-srgbSeg1End)*float64(i)/float64(srgbSeg2Steps)
		t.seg2[i] = 1.055*math.Pow(x, 1/2.4) - 0.055
	}
	for i := range t.seg3 {
		x := srgbSeg2End + (1.0-srgbSeg2End)*float64(i)/float64(srgbSeg3Steps)
		t.seg3[i] = 1.055*math.Pow(x, 1/2.4) - 0.055
	}
	t.seg3[srgbSeg3Steps] = 1.0
	return t
}

// readRestrictedICC 按ISO15076-1解析矩阵或灰度ICC配置，支持输入、显示及颜色空间类并允许附带多维查找表标签
// 入参: ctx 上下文, profile ICC配置
// 返回: iccTransform 颜色转换参数, error 错误信息
func readRestrictedICC(ctx context.Context, profile []byte) (iccTransform, error) {
	var result iccTransform
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if len(profile) < 132 || uint64(binary.BigEndian.Uint32(profile)) != uint64(len(profile)) || string(profile[36:40]) != "acsp" {
		return result, FormatError("ICC profile header")
	}
	if profile[8] != 2 && profile[8] != 4 {
		return result, UnsupportedError("ICC profile version")
	}
	if class := string(profile[12:16]); class != "scnr" && class != "mntr" && class != "spac" {
		return result, UnsupportedError("JP2 requires an ICC input, display or colorspace profile")
	}
	if string(profile[20:24]) != "XYZ " {
		return result, UnsupportedError("JP2 requires an ICC XYZ connection space")
	}
	switch string(profile[16:20]) {
	case "GRAY":
		result.count = 1
	case "RGB ":
		result.count = 3
	default:
		return result, UnsupportedError("JP2 requires an ICC gray or matrix RGB profile")
	}
	tags := [7]iccTag{{name: "kTRC"}, {name: "rTRC"}, {name: "gTRC"}, {name: "bTRC"}, {name: "rXYZ"}, {name: "gXYZ"}, {name: "bXYZ"}}
	count := uint64(binary.BigEndian.Uint32(profile[128:132]))
	start := uint64(132) + 12*count
	if start > uint64(len(profile)) {
		return result, FormatError("ICC tag table length")
	}
	hasLUT := false
	for pos := 132; uint64(pos) < start; pos += 12 {
		if (pos-132)%12288 == 0 {
			if err := ctx.Err(); err != nil {
				return result, err
			}
		}
		name := string(profile[pos : pos+4])
		offset := uint64(binary.BigEndian.Uint32(profile[pos+4 : pos+8]))
		size := uint64(binary.BigEndian.Uint32(profile[pos+8 : pos+12]))
		if offset < start || offset&3 != 0 || size < 8 || offset+size > uint64(len(profile)) {
			return result, FormatError("ICC tag extent")
		}
		if (name[:3] == "A2B" || name[:3] == "D2B") && name[3] >= '0' && name[3] <= '3' {
			hasLUT = true
		}
		for i := range tags {
			if name == tags[i].name {
				if tags[i].data != nil {
					return result, FormatError("duplicate ICC transform tag")
				}
				tags[i].data = profile[offset : offset+size]
			}
		}
	}
	if result.count == 1 {
		if tags[0].data == nil && hasLUT {
			return result, UnsupportedError("ICC profile requires multidimensional transform")
		}
		curve, err := readICCCurve(ctx, tags[0].data, profile[8])
		result.curves[0] = curve
		return result, err
	}
	if hasLUT {
		for i := 1; i < len(tags); i++ {
			if tags[i].data == nil {
				return result, UnsupportedError("ICC profile requires multidimensional transform")
			}
		}
	}
	for i := range result.count {
		curve, err := readICCCurve(ctx, tags[1+i].data, profile[8])
		if err != nil {
			return result, err
		}
		result.curves[i] = curve
		data := tags[4+i].data
		if len(data) != 20 || string(data[:4]) != "XYZ " || binary.BigEndian.Uint32(data[4:8]) != 0 {
			return result, FormatError("ICC colorant tag")
		}
		for row := range 3 {
			for k := range 3 {
				result.matrix[row][i] += iccDisplayMatrix[row][k] * iccFixed(data[8+4*k:])
			}
		}
	}
	return result, nil
}

// readICCCurve 读取恒等、幂函数、采样及参数曲线
// 入参: ctx 上下文, data 标签数据, version ICC配置文件的主版本号
// 返回: iccCurve 曲线, error 错误信息
func readICCCurve(ctx context.Context, data []byte, version byte) (iccCurve, error) {
	curve := iccCurve{param: [7]float64{1}}
	if err := ctx.Err(); err != nil {
		return curve, err
	}
	if len(data) < 12 || binary.BigEndian.Uint32(data[4:8]) != 0 {
		return curve, FormatError("ICC tone curve tag")
	}
	switch string(data[:4]) {
	case "curv":
		count := uint64(binary.BigEndian.Uint32(data[8:12]))
		if 12+count*2 != uint64(len(data)) {
			return curve, FormatError("ICC sampled curve length")
		}
		if count == 1 {
			curve.param[0] = float64(binary.BigEndian.Uint16(data[12:14])) / 256
		} else if count > 1 {
			curve.table = data[12:]
			for i := 2; i < len(curve.table); i += 2 {
				if i&8191 == 0 {
					if err := ctx.Err(); err != nil {
						return curve, err
					}
				}
				if binary.BigEndian.Uint16(curve.table[i:]) < binary.BigEndian.Uint16(curve.table[i-2:]) {
					return curve, FormatError("ICC tone curve is not increasing")
				}
			}
		}
	case "para":
		if version != 4 {
			return curve, FormatError("ICC parametric curve requires version 4")
		}
		curve.kind = binary.BigEndian.Uint16(data[8:10])
		if curve.kind > 4 {
			return curve, UnsupportedError("ICC parametric curve function")
		}
		count := [...]int{1, 3, 4, 5, 7}
		if binary.BigEndian.Uint16(data[10:12]) != 0 || len(data) != 12+4*count[curve.kind] {
			return curve, FormatError("ICC parametric curve length")
		}
		for i := range count[curve.kind] {
			curve.param[i] = iccFixed(data[12+4*i:])
		}
	default:
		return curve, UnsupportedError("ICC tone curve type")
	}
	if err := curve.validate(); err != nil {
		return curve, err
	}
	return curve, nil
}

// iccFixed 读取ICC有符号15.16定点数
// 入参: data 定点数数据
// 返回: float64 数值
func iccFixed(data []byte) float64 {
	return float64(int32(binary.BigEndian.Uint32(data))) / 65536
}

// srgbTransferLUT 通过三段高精度线性插值计算sRGB传递函数近似值
// 入参: value 位于(srgbLinearCut, 1)区间内的线性强度
// 返回: float64 近似编码值
func srgbTransferLUT(value float64) float64 {
	if value < srgbSeg1End {
		pos := (value - srgbLinearCut) * srgbSeg1Scale
		idx := int(pos)
		lo := srgbTables.seg1[idx]
		return lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
	}
	if value < srgbSeg2End {
		pos := (value - srgbSeg1End) * srgbSeg2Scale
		idx := int(pos)
		lo := srgbTables.seg2[idx]
		return lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
	}
	pos := (value - srgbSeg2End) * srgbSeg3Scale
	idx := int(pos)
	lo := srgbTables.seg3[idx]
	return lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
}

// srgbTransferQuant 使用分段查表加安全边界回退将线性强度量化到目标范围，与精确math.Pow保持0 LSB误差
// 入参: value 线性强度, scale 目标满量程
// 返回: int64 量化整数值
func srgbTransferQuant(value, scale float64) int64 {
	if value <= 0 || scale <= 0 {
		return 0
	}
	if value >= 1 {
		return int64(math.Floor(scale + 0.5))
	}
	if value <= srgbLinearCut {
		return int64(math.Floor(12.92*value*scale + 0.5))
	}
	scaled := srgbTransferLUT(value) * scale
	q := math.Floor(scaled + 0.5)
	diff := scaled - q
	safe := 0.5 - srgbLUTErrBound*scale
	if diff < safe && diff > -safe {
		return int64(q)
	}
	return int64(math.Floor((1.055*math.Pow(value, 1/2.4)-0.055)*scale + 0.5))
}

// makeICCDisplayMatrix 通过Bradford色适应计算D50白点下XYZ到线性sRGB的转换矩阵
// 返回: [3][3]float64 XYZ到线性sRGB的转换矩阵
func makeICCDisplayMatrix() [3][3]float64 {
	primaries := [3][3]float64{{0.64 / 0.33, 0.30 / 0.60, 0.15 / 0.06}, {1, 1, 1}, {0.03 / 0.33, 0.10 / 0.60, 0.79 / 0.06}}
	d65 := [3]float64{0.3127 / 0.3290, 1, (1 - 0.3127 - 0.3290) / 0.3290}
	d50 := [3]float64{0.9642, 1, 0.8249}
	inverse := invertICCMatrix(primaries)
	for col := range 3 {
		var scale float64
		for k := range 3 {
			scale += inverse[col][k] * d65[k]
		}
		for row := range 3 {
			primaries[row][col] *= scale
		}
	}
	bradford := [3][3]float64{{0.8951, 0.2664, -0.1614}, {-0.7502, 1.7135, 0.0367}, {0.0389, -0.0685, 1.0296}}
	inverse = invertICCMatrix(bradford)
	for row := range 3 {
		var source, target float64
		for k := range 3 {
			source += bradford[row][k] * d50[k]
			target += bradford[row][k] * d65[k]
		}
		for k := range 3 {
			bradford[row][k] *= target / source
		}
	}
	return multiplyICCMatrix(invertICCMatrix(primaries), multiplyICCMatrix(inverse, bradford))
}

// multiplyICCMatrix 计算三阶矩阵乘积
// 入参: a 左矩阵, b 右矩阵
// 返回: [3][3]float64 乘积
func multiplyICCMatrix(a, b [3][3]float64) [3][3]float64 {
	var result [3][3]float64
	for row := range 3 {
		for col := range 3 {
			for k := range 3 {
				result[row][col] += a[row][k] * b[k][col]
			}
		}
	}
	return result
}

// invertICCMatrix 求可逆三阶矩阵的逆矩阵
// 入参: m 可逆矩阵
// 返回: [3][3]float64 逆矩阵
func invertICCMatrix(m [3][3]float64) [3][3]float64 {
	var result [3][3]float64
	for row := range 3 {
		for col := range 3 {
			result[col][row] = m[(row+1)%3][(col+1)%3]*m[(row+2)%3][(col+2)%3] - m[(row+1)%3][(col+2)%3]*m[(row+2)%3][(col+1)%3]
		}
	}
	determinant := m[0][0]*result[0][0] + m[0][1]*result[1][0] + m[0][2]*result[2][0]
	for row := range 3 {
		for col := range 3 {
			result[row][col] /= determinant
		}
	}
	return result
}

// Image 将原始分量转换为标准图像，输出原点为零，不修改原图
// 显示通道最高支持16位精度，更高精度须通过Component读取原始样本
// 资源限制仅用于输出图像和转换缓存，不包含原图内存
// 入参: ctx 上下文, limits 输出及转换缓存的资源限制
// 返回: image.Image 图像副本, error 错误信息
func (r *Raster) Image(ctx context.Context, limits Limits) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("nil raster")
	}
	if err := validateInfo(r.info); err != nil {
		return nil, err
	}
	limits = limits.normalized()
	metadata := displayMetadataMemory
	if len(r.info.ICCProfile) != 0 {
		metadata += iccTransformMemory
	}
	if _, err := checkTotal("display memory", 0, metadata, limits.MaxMemoryBytes); err != nil {
		return nil, err
	}
	info := r.info
	info.Bounds = r.extent
	plan, err := makeDisplayPlan(ctx, info)
	if err != nil {
		return nil, err
	}
	plan.grid = displayGrid(r.info.Bounds, plan.step)
	return renderRasterImage(ctx, r, plan, limits)
}

// memory 检查输出尺寸并计算图像及转换参数的内存用量，不含可选查找表
// 入参: limits 资源限制
// 返回: uint64 内存字节数, error 错误信息
func (p displayPlan) memory(limits Limits) (uint64, error) {
	pixels, err := checkedProduct("display samples", uint64(p.grid.Dx()), uint64(p.grid.Dy()), limits.MaxSamples)
	if err != nil {
		return 0, err
	}
	memory, err := checkedProduct("display memory", pixels, uint64(p.bytesPerPixel), min(limits.MaxMemoryBytes, uint64(^uint(0)>>1)))
	if err != nil {
		return 0, err
	}
	metadata := displayMetadataMemory
	if p.icc != nil {
		metadata += iccTransformMemory
	}
	return checkTotal("display memory", memory, metadata, limits.MaxMemoryBytes)
}

// supportBounds 返回覆盖所有分量存储范围的参考网格区域
// 返回: image.Rectangle 解码所需区域
func (r *Raster) supportBounds() image.Rectangle {
	bounds := r.info.Bounds
	for _, c := range r.components {
		if c.storage.Empty() {
			continue
		}
		x0 := int64(c.storage.Min.X) * int64(c.info.XStep)
		y0 := int64(c.storage.Min.Y) * int64(c.info.YStep)
		x1 := int64(c.storage.Max.X-1)*int64(c.info.XStep) + 1
		y1 := int64(c.storage.Max.Y-1)*int64(c.info.YStep) + 1
		bounds = bounds.Union(image.Rect(int(max(x0, int64(r.extent.Min.X))), int(max(y0, int64(r.extent.Min.Y))), int(min(x1, int64(r.extent.Max.X))), int(min(y1, int64(r.extent.Max.Y)))))
	}
	return bounds
}

// needsTile 判断瓦片是否包含目标区域或显示所需的相邻样本
// 入参: bounds 降低分辨率后的瓦片参考网格边界
// 返回: bool 是否需要解码
func (r *Raster) needsTile(bounds image.Rectangle) bool {
	for _, c := range r.components {
		if componentBounds(bounds, c.info).Overlaps(c.storage) {
			return true
		}
	}
	return false
}

// tileRange 计算目标区域覆盖的瓦片行列范围
// 入参: bounds 降低分辨率后的参考网格区域, reduce 分辨率缩减级数
// 返回: image.Rectangle 瓦片行列范围
func (s *streamIndex) tileRange(bounds image.Rectangle, reduce int) image.Rectangle {
	if bounds.Empty() {
		return image.Rectangle{}
	}
	scale := int64(1) << reduce
	x0 := max(0, int64(bounds.Min.X)*scale-int64(s.tileOrigin.X)) / int64(s.tileSize[0])
	y0 := max(0, int64(bounds.Min.Y)*scale-int64(s.tileOrigin.Y)) / int64(s.tileSize[1])
	x1 := max(0, int64(bounds.Max.X-1)*scale-int64(s.tileOrigin.X))/int64(s.tileSize[0]) + 1
	y1 := max(0, int64(bounds.Max.Y-1)*scale-int64(s.tileOrigin.Y))/int64(s.tileSize[1]) + 1
	return image.Rect(int(min(x0, int64(s.columns))), int(min(y0, int64(s.rows))), int(min(x1, int64(s.columns))), int(min(y1, int64(s.rows))))
}

// estimateTileMemory 估算单个独立瓦片解码时的峰值工作内存，用于确定安全并发瓦片数
// 入参: index 瓦片索引
// 返回: uint64 估算字节数
func (d *Decoder) estimateTileMemory(index int) uint64 {
	tb := reduceBounds(d.index.tileBounds(index), d.options.Reduce)
	pixels := uint64(tb.Dx()) * uint64(tb.Dy())
	activeComp := uint64(min(3, len(d.info.Components)))
	return pixels*activeComp*8 + uint64(max(tb.Dx(), tb.Dy()))*128 + 262144
}

// decodeSupportingTiles 解码目标区域及显示所需相邻样本所在的瓦片，多独立瓦片自动启用瓦片级并行
// 入参: ctx 上下文, result 目标图像, limits 可用资源限制, skip 已重建瓦片索引，负值表示不跳过
// 返回: error 错误信息
func (d *Decoder) decodeSupportingTiles(ctx context.Context, result *Raster, limits Limits, skip int) error {
	area := d.index.tileRange(result.supportBounds(), d.options.Reduce)
	if skip < 0 {
		if err := d.prepareTileCache(ctx, result, limits); err != nil {
			return err
		}
	} else {
		d.clearTileCache()
	}
	var tiles []int
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			index := y*d.index.columns + x
			if index == skip || !result.needsTile(reduceBounds(d.index.tileBounds(index), d.options.Reduce)) {
				continue
			}
			tiles = append(tiles, index)
		}
	}
	if len(tiles) == 0 {
		return ctx.Err()
	}
	fullImage := result.info.Bounds == result.extent
	if fullImage && skip < 0 {
		defer d.clearTileCache()
	}
	workers := resolveWorkers(d.options.Workers)
	if len(tiles) >= 2 && (len(d.cache) == 0 || fullImage) && workers >= 2 {
		tileWorkers := min(workers, len(tiles))
		estMem := d.estimateTileMemory(tiles[0])
		if estMem > 0 && limits.MaxMemoryBytes/estMem < uint64(tileWorkers) {
			tileWorkers = int(limits.MaxMemoryBytes / estMem)
		}
		if tileWorkers >= 2 {
			return d.decodeTilesParallel(ctx, tiles, result, limits, tileWorkers, max(1, workers/tileWorkers))
		}
	}
	for _, index := range tiles {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := d.decodeCachedTile(ctx, index, result, limits)
		var limitErr *LimitError
		if err != nil && len(d.cache) != 0 && errors.As(err, &limitErr) {
			d.clearTileCache()
			err = d.decodeTile(ctx, index, result, limits)
		}
		if err != nil {
			return fmt.Errorf("tile %d: %w", index, err)
		}
	}
	return nil
}

// decodeTilesParallel 无锁并发解码互不重叠的独立瓦片，均分预算不足时对未完成瓦片串行回退
// 入参: ctx 上下文, tiles 待解码瓦片索引列表, result 目标图像, limits 总可用资源限制, tileWorkers 瓦片级并发数, innerWorkers 单瓦片内并发上限
// 返回: error 错误信息
func (d *Decoder) decodeTilesParallel(ctx context.Context, tiles []int, result *Raster, limits Limits, tileWorkers, innerWorkers int) error {
	cacheMem := d.tileCacheMemory()
	if cacheMem >= limits.MaxMemoryBytes {
		d.clearTileCache()
		cacheMem = 0
	}
	tileLimits := limits
	tileLimits.MaxMemoryBytes = (limits.MaxMemoryBytes - cacheMem) / uint64(tileWorkers)
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	count := len(tiles)
	doneFlags := make([]atomic.Bool, count)
	var next atomic.Int64
	var mu sync.Mutex
	var firstErr error
	var limitFallback bool
	var panicValue any
	var panicked bool
	pools := d.ensureTilePools(tileWorkers, innerWorkers)
	var wg sync.WaitGroup
	workerLoop := func(workerID int) {
		var localPool *waveletPool
		if pools != nil {
			localPool = pools[workerID]
		}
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
			pos := int(next.Add(1) - 1)
			if pos >= count {
				break
			}
			if err := child.Err(); err != nil {
				next.Add(int64(count))
				break
			}
			index := tiles[pos]
			var err error
			if prepared := d.cachedTile(index); prepared != nil {
				err = d.reconstructTileWorkers(child, prepared, result, tileLimits, innerWorkers, localPool)
			} else {
				err = d.decodeTileWorkers(child, index, result, tileLimits, innerWorkers, localPool)
			}
			if err == nil {
				doneFlags[pos].Store(true)
				continue
			}
			var limitErr *LimitError
			mu.Lock()
			if errors.As(err, &limitErr) {
				limitFallback = true
			} else if firstErr == nil {
				firstErr = fmt.Errorf("tile %d: %w", index, err)
				cancel()
			}
			mu.Unlock()
			next.Add(int64(count))
			break
		}
		finished = true
	}
	wg.Add(tileWorkers - 1)
	for id := 1; id < tileWorkers; id++ {
		go func(workerID int) {
			defer wg.Done()
			workerLoop(workerID)
		}(id)
	}
	workerLoop(0)
	wg.Wait()
	if panicked {
		panic(panicValue)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if firstErr != nil {
		return firstErr
	}
	if limitFallback {
		for pos, index := range tiles {
			if doneFlags[pos].Load() {
				continue
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := d.decodeTile(ctx, index, result, limits); err != nil {
				return fmt.Errorf("tile %d: %w", index, err)
			}
		}
	}
	return nil
}

// decodeDirectDisplay 跳过中间整图Raster分配，将各瓦片解码结果直接融合写入标准图像，调用前须持有解码器锁
// 入参: ctx 上下文, plan 显示参数
// 返回: image.Image 标准图像, error 错误信息
func (d *Decoder) decodeDirectDisplay(ctx context.Context, plan displayPlan) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.closed {
		return nil, fmt.Errorf("decoder is closed")
	}
	limits, err := d.decodeLimits()
	if err != nil {
		return nil, err
	}
	d.clearTileCache()
	m, pix := displayImage(plan)
	target := &directDisplayTarget{
		pix:    pix,
		grid:   plan.grid,
		stride: plan.grid.Dx() * plan.bytesPerPixel,
		plan:   plan,
	}
	area := d.index.tileRange(plan.grid, d.options.Reduce)
	var tiles []int
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			index := y*d.index.columns + x
			if !reduceBounds(d.index.tileBounds(index), d.options.Reduce).Overlaps(plan.grid) {
				continue
			}
			tiles = append(tiles, index)
		}
	}
	if len(tiles) == 0 {
		return m, ctx.Err()
	}
	workers := resolveWorkers(d.options.Workers)
	if len(tiles) >= 2 && workers >= 2 {
		tileWorkers := min(workers, len(tiles))
		estMem := d.estimateTileMemory(tiles[0])
		if estMem > 0 && limits.MaxMemoryBytes/estMem < uint64(tileWorkers) {
			tileWorkers = int(limits.MaxMemoryBytes / estMem)
		}
		if tileWorkers >= 2 {
			if err := d.decodeTilesDirectParallel(ctx, tiles, target, limits, tileWorkers, max(1, workers/tileWorkers)); err != nil {
				return nil, err
			}
			return m, nil
		}
	}
	pool := d.ensureWaveletPool(d.options.Workers)
	for _, index := range tiles {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := d.decodeTileDirectWorkers(ctx, index, target, limits, d.options.Workers, pool); err != nil {
			return nil, fmt.Errorf("tile %d: %w", index, err)
		}
	}
	return m, nil
}

// decodeTilesDirectParallel 无锁并发解码互不重叠瓦片并直接融合写入标准图像，均分预算不足时串行回退
// 入参: ctx 上下文, tiles 瓦片索引列表, target 直写图像目标, limits 总可用预算, tileWorkers 瓦片并发数, innerWorkers 单瓦片内并发上限
// 返回: error 错误信息
func (d *Decoder) decodeTilesDirectParallel(ctx context.Context, tiles []int, target *directDisplayTarget, limits Limits, tileWorkers, innerWorkers int) error {
	tileLimits := limits
	tileLimits.MaxMemoryBytes = limits.MaxMemoryBytes / uint64(tileWorkers)
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	count := len(tiles)
	doneFlags := make([]atomic.Bool, count)
	var next atomic.Int64
	var mu sync.Mutex
	var firstErr error
	var limitFallback bool
	var panicValue any
	var panicked bool
	pools := d.ensureTilePools(tileWorkers, innerWorkers)
	var wg sync.WaitGroup
	workerLoop := func(workerID int) {
		var localPool *waveletPool
		if pools != nil {
			localPool = pools[workerID]
		}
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
			pos := int(next.Add(1) - 1)
			if pos >= count {
				break
			}
			if err := child.Err(); err != nil {
				next.Add(int64(count))
				break
			}
			index := tiles[pos]
			err := d.decodeTileDirectWorkers(child, index, target, tileLimits, innerWorkers, localPool)
			if err == nil {
				doneFlags[pos].Store(true)
				continue
			}
			var limitErr *LimitError
			mu.Lock()
			if errors.As(err, &limitErr) {
				limitFallback = true
			} else if firstErr == nil {
				firstErr = fmt.Errorf("tile %d: %w", index, err)
				cancel()
			}
			mu.Unlock()
			next.Add(int64(count))
			break
		}
		finished = true
	}
	wg.Add(tileWorkers - 1)
	for id := 1; id < tileWorkers; id++ {
		go func(workerID int) {
			defer wg.Done()
			workerLoop(workerID)
		}(id)
	}
	workerLoop(0)
	wg.Wait()
	if panicked {
		panic(panicValue)
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if firstErr != nil {
		return firstErr
	}
	if limitFallback {
		pool := d.ensureWaveletPool(d.options.Workers)
		for pos, index := range tiles {
			if doneFlags[pos].Load() {
				continue
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := d.decodeTileDirectWorkers(ctx, index, target, limits, d.options.Workers, pool); err != nil {
				return fmt.Errorf("tile %d: %w", index, err)
			}
		}
	}
	return nil
}

// decodeTileDirectWorkers 按指定并发上限和工作池解码单个瓦片并直接融合写入标准图像
// 入参: ctx 上下文, tile 瓦片索引, target 直写图像目标, limits 可用资源限制, workers 瓦片内并发上限, pool 可复用工作池
// 返回: error 错误信息
func (d *Decoder) decodeTileDirectWorkers(ctx context.Context, tile int, target *directDisplayTarget, limits Limits, workers int, pool *waveletPool) error {
	prepared, err := d.prepareTile(ctx, tile, target.grid, limits)
	if err != nil {
		return err
	}
	if prepared.memory >= limits.MaxMemoryBytes {
		return &LimitError{Resource: "tile memory", Limit: limits.MaxMemoryBytes, Required: prepared.memory + 1}
	}
	limits.MaxMemoryBytes -= prepared.memory
	return d.reconstructTileDirectWorkers(ctx, prepared, target, limits, workers, pool)
}

// reconstructTileDirectWorkers 合并同瓦片多分量并发重建并单趟融合直出标准图像像素缓冲，消除中间Raster与全图色彩回写
// 入参: ctx 上下文, tile 瓦片解码状态, target 直写图像目标, limits 可用资源限制, workers 瓦片内并发上限, pool 可复用工作池
// 返回: error 错误信息
func (d *Decoder) reconstructTileDirectWorkers(ctx context.Context, tile *tileDecoding, target *directDisplayTarget, limits Limits, workers int, pool *waveletPool) error {
	params, layouts := tile.params, tile.layouts
	var firstBatch tileBatchLayouts
	hasFirstBatch := false
	if n := len(layouts); n > 0 && n <= 4 {
		minCount := 1
		if params.defaults.mct {
			minCount = 3
		}
		var windows [4]image.Rectangle
		var precisions [4]uint8
		for c := range n {
			windows[c] = target.grid
			precisions[c] = 8
		}
		firstBatch = d.prepareTileBatchLayouts(tile, 0, minCount, n, windows[:n], precisions[:n])
		hasFirstBatch = true
		if canUseRollingComponents(firstBatch.compLayouts[:n], firstBatch.areas[:n], firstBatch.useCompact[:n], limits, workers) {
			return reconstructRollingToDirect(ctx, d.source, firstBatch.compLayouts[:n], firstBatch.quants[:n], target, params.defaults.mct, firstBatch.useCompact[0], limits, workers, pool)
		}
	}
	syccDone := false
	for first := 0; first < len(layouts); {
		minCount := 1
		if first == 0 && params.defaults.mct {
			minCount = 3
		}
		maxCount := min(4, len(layouts)-first)
		var windows [4]image.Rectangle
		var precisions [4]uint8
		for c := range maxCount {
			windows[c] = target.grid
			precisions[c] = 8
		}
		var batch tileBatchLayouts
		if first == 0 && hasFirstBatch {
			batch = firstBatch
		} else {
			batch = d.prepareTileBatchLayouts(tile, first, minCount, maxCount, windows[:maxCount], precisions[:maxCount])
		}
		samples, count, err := d.reconstructTileBatch(ctx, tile, minCount, maxCount, precisions[:maxCount], &batch, limits, workers, pool)
		if err != nil {
			return err
		}
		releaseSamples := func() {
			for c := range count {
				samples[c].release()
			}
		}
		switch target.plan.space {
		case ColorGray:
			if target.plan.alpha < 0 {
				err = storeDirectGray(ctx, pool, target, samples[0], workers)
			} else if first == 0 && count == 2 {
				err = storeDirectGrayAlpha(ctx, pool, target, samples[0], samples[1], workers)
			} else if first == 0 {
				err = storeDirectGrayAlphaColor(ctx, pool, target, samples[0], workers)
			} else {
				err = storeDirectChannel(ctx, pool, target, samples[0], 3, false, workers)
			}
		case ColorSRGB:
			if first == 0 && count >= 3 {
				if params.defaults.mct {
					if count == 4 && sameSampleKind(samples[:4]) {
						err = storeDirectRGBAMCT(ctx, pool, target, samples[:4], true, params.styles[0].reversible, workers)
					} else {
						err = storeDirectRGBAMCT(ctx, pool, target, samples[:3], false, params.styles[0].reversible, workers)
						if err == nil && count == 4 {
							err = storeDirectChannel(ctx, pool, target, samples[3], 3, false, workers)
						}
					}
				} else if sameSampleKind(samples[:count]) {
					err = storeDirectRGBA(ctx, pool, target, samples[:count], count == 4, workers)
				} else if sameSampleKind(samples[:3]) {
					err = storeDirectRGBA(ctx, pool, target, samples[:3], false, workers)
					if err == nil && count == 4 {
						err = storeDirectChannel(ctx, pool, target, samples[3], 3, false, workers)
					}
				} else {
					for c := range count {
						if err = storeDirectChannel(ctx, pool, target, samples[c], first+c, first+c == 2 && target.plan.alpha < 0, workers); err != nil {
							break
						}
					}
				}
			} else {
				for c := range count {
					if err = storeDirectChannel(ctx, pool, target, samples[c], first+c, first+c == 2 && target.plan.alpha < 0, workers); err != nil {
						break
					}
				}
			}
		case ColorSYCC:
			if first == 0 && count >= 3 {
				err = storeDirectSYCC(ctx, pool, target, samples[:count], count == 4, params.defaults.mct, params.styles[0].reversible, workers)
				syccDone = true
			} else {
				for c := range count {
					if err = storeDirectChannel(ctx, pool, target, samples[c], first+c, first+c == 2 && target.plan.alpha < 0, workers); err != nil {
						break
					}
				}
			}
		}
		releaseSamples()
		if err != nil {
			return err
		}
		first += count
	}
	if target.plan.space == ColorSYCC && !syccDone {
		tileArea := reduceBounds(layouts[0].bounds, d.options.Reduce).Intersect(target.grid)
		return convertDirectSYCCInPlace(ctx, pool, target, tileArea, workers)
	}
	return nil
}

// validate 检查曲线参数定义域及单调性
// 返回: error 错误信息
func (c iccCurve) validate() error {
	g, a, b, slope, d, e, f := c.param[0], c.param[1], c.param[2], c.param[3], c.param[4], c.param[5], c.param[6]
	if g <= 0 {
		return FormatError("ICC tone curve gamma")
	}
	if c.kind == 1 || c.kind == 2 {
		if a <= 0 {
			return FormatError("ICC tone curve scale")
		}
	}
	if c.kind == 3 || c.kind == 4 {
		if a < 0 || slope < 0 || (d <= 1 && a*max(0, d)+b < 0) {
			return FormatError("ICC tone curve domain")
		}
		if c.kind == 3 {
			e, f = 0, 0
		}
		if d > 0 && d <= 1 && math.Pow(a*d+b, g)+e+1.0/65536 < slope*d+f {
			return FormatError("ICC tone curve is not increasing")
		}
	}
	return nil
}

// value 将设备值转换为归一化线性强度
// 入参: x 归一化设备值
// 返回: float64 线性强度
func (c iccCurve) value(x float64) float64 {
	x = max(0, min(1, x))
	if len(c.table) > 0 {
		position := x * float64(len(c.table)/2-1)
		index := min(int(position), len(c.table)/2-2)
		lo := float64(binary.BigEndian.Uint16(c.table[2*index:]))
		hi := float64(binary.BigEndian.Uint16(c.table[2*index+2:]))
		return (lo + (hi-lo)*(position-float64(index))) / 65535
	}
	g, a, b, slope, d, e, f := c.param[0], c.param[1], c.param[2], c.param[3], c.param[4], c.param[5], c.param[6]
	var value float64
	switch c.kind {
	case 0:
		value = math.Pow(x, g)
	case 1, 2:
		if x >= -b/a {
			value = math.Pow(max(0, a*x+b), g)
		}
		if c.kind == 2 {
			value += slope
		}
	case 3, 4:
		if x >= d {
			value = math.Pow(max(0, a*x+b), g)
			if c.kind == 4 {
				value += e
			}
		} else {
			value = slope * x
			if c.kind == 4 {
				value += f
			}
		}
	}
	return max(0, min(1, value))
}

// convertLinear 将归一化设备值经输入TRC与矩阵转换为线性sRGB强度
// 入参: values 归一化设备值
// 返回: [3]float64 线性sRGB强度
func (t *iccTransform) convertLinear(values [3]float64) [3]float64 {
	for i := range t.count {
		if len(t.input[i]) == 0 {
			values[i] = t.curves[i].value(values[i])
		} else {
			position := max(0, min(1, values[i])) * float64(len(t.input[i])-1)
			index := min(int(position), len(t.input[i])-2)
			values[i] = t.input[i][index] + (t.input[i][index+1]-t.input[i][index])*(position-float64(index))
		}
	}
	if t.count == 1 {
		return [3]float64{values[0], values[0], values[0]}
	}
	var output [3]float64
	for row := range output {
		output[row] = t.matrix[row][0]*values[0] + t.matrix[row][1]*values[1] + t.matrix[row][2]*values[2]
	}
	return output
}

// convertQuant 将归一化设备值直接转换为量化后的sRGB整数样本，消除逐像素math.Pow并保持0 LSB误差
// 入参: values 归一化设备值, scale 量化满量程（支持含预乘透明度的缩放）
// 返回: [3]int64 量化sRGB值
func (t *iccTransform) convertQuant(values [3]float64, scale float64) [3]int64 {
	linear := t.convertLinear(values)
	if t.count == 1 {
		q := srgbTransferQuant(linear[0], scale)
		return [3]int64{q, q, q}
	}
	return [3]int64{
		srgbTransferQuant(linear[0], scale),
		srgbTransferQuant(linear[1], scale),
		srgbTransferQuant(linear[2], scale),
	}
}

// prepare 为1至12位精度通道预建输入TRC整数查表，内存或像素数不足时仍逐值计算
// 入参: ctx 上下文, info 图像信息, channels 颜色通道, pixels 输出像素总数, budget 可用字节数
// 返回: error 错误信息
func (t *iccTransform) prepare(ctx context.Context, info Info, channels [3]int, pixels, budget uint64) error {
	for i := range t.count {
		if err := ctx.Err(); err != nil {
			return err
		}
		precision := channelSpec(info, channels[i]).Precision
		if precision > 12 || len(t.input[i]) != 0 {
			continue
		}
		count := 1 << precision
		if precision > 8 && pixels < uint64(count) {
			continue
		}
		memory := uint64(count) * 8
		if memory > budget {
			continue
		}
		budget -= memory
		table := make([]float64, count)
		inv := 1.0 / float64(count-1)
		for j := range table {
			table[j] = t.curves[i].value(float64(j) * inv)
		}
		t.input[i] = table
	}
	return ctx.Err()
}
