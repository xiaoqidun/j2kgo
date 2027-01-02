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
	"image/color"
	"math"
	"sync"
	"sync/atomic"
)

// sYCC到sRGB的标准转换系数常量
const (
	syccCrR = 1.402
	syccCbG = 0.114 * 1.772 / 0.587
	syccCrG = 0.299 * 1.402 / 0.587
	syccCbB = 1.772
)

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

// srgb8Tables 预计算的8位sRGB零误差精确分段查表
var srgb8Tables = makeSRGB8FastTables()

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
	pix        []byte
	grid       image.Rectangle
	stride     int
	plan       displayPlan
	scaleLUTs  [4][]uint16
	subsampled bool
}

// srgbTransferTables 保存三段非均匀分布的sRGB输出传递函数查找表
type srgbTransferTables struct {
	seg1 [srgbSeg1Steps + 1]float64
	seg2 [srgbSeg2Steps + 1]float64
	seg3 [srgbSeg3Steps + 1]float64
}

// srgb8FastTables 保存4096桶加256精确临界阈值的8位sRGB查表，与math.Pow保持0 LSB误差
type srgb8FastTables struct {
	base [4097]uint8
	edge [256]float64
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

// renderRasterImage 按显示参数生成独立图像
// 入参: ctx 上下文, raster 原始图像, plan 显示参数
// 返回: image.Image 显示图像, error 错误信息
func renderRasterImage(ctx context.Context, raster *Raster, plan displayPlan) (image.Image, error) {
	return renderRasterImageWorkers(ctx, raster, plan, 0)
}

// renderRasterImageWorkers 按显示参数和并发上限生成独立图像
// 入参: ctx 上下文, raster 原始图像, plan 显示参数, workers 并发上限
// 返回: image.Image 显示图像, error 错误信息
func renderRasterImageWorkers(ctx context.Context, raster *Raster, plan displayPlan, workers int) (image.Image, error) {
	return renderRasterImageWithPool(ctx, raster, plan, workers, nil)
}

// renderRasterImageWithPool 复用持久化工作池按显示参数生成独立图像
// 入参: ctx 上下文, raster 原始图像, plan 显示参数, workers 并发上限, pool 持久化工作池，可为nil
// 返回: image.Image 显示图像, error 错误信息
func renderRasterImageWithPool(ctx context.Context, raster *Raster, plan displayPlan, workers int, pool *waveletPool) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := plan.checkSize(); err != nil {
		return nil, err
	}
	pixels := uint64(plan.grid.Dx()) * uint64(plan.grid.Dy())
	if plan.icc != nil && !plan.premultiplied && pixels >= 256 {
		if err := plan.icc.prepare(ctx, raster.info, plan.colors, pixels); err != nil {
			return nil, err
		}
	}
	m, data := displayImage(plan)
	if ok, err := renderFast8(ctx, data, raster, plan, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	if ok, err := renderFast16(ctx, data, raster, plan, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	if ok, err := renderFastSYCC(ctx, data, raster, plan, workers, pool); ok || err != nil {
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	if ok, err := renderFastICC(ctx, data, raster, plan, workers, pool); ok || err != nil {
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
// 入参: c 分量, grid 显示网格, step 网格步长
// 返回: []int 列偏移切片
func buildComponentXMap(c *Component, grid image.Rectangle, step int) []int {
	w := grid.Dx()
	table := make([]int, w)
	minX, maxX := c.storage.Min.X, c.storage.Max.X-1
	gx0 := grid.Min.X * step
	xStep, xOff := c.info.XStep, c.info.XOffset
	for x := range w {
		cx := max(minX, min(maxX, registeredCoordinate(gx0+x*step, xStep, xOff)))
		table[x] = cx - minX
	}
	return table
}

// componentRowOffset 计算显示行在分量数据切片中的起始字节偏移
// 入参: c 分量, gy 参考网格纵坐标
// 返回: int 字节偏移
func componentRowOffset(c *Component, gy int) int {
	cy := max(c.storage.Min.Y, min(c.storage.Max.Y-1, registeredCoordinate(gy, c.info.YStep, c.info.YOffset)))
	return (cy - c.storage.Min.Y) * c.storage.Dx() * c.width
}

// makeScale16LUT 为低于16位的无符号通道预建到65535满量程的查表，高于12位时返回nil
// 入参: precision 通道精度
// 返回: []uint16 查表切片
func makeScale16LUT(precision uint8) []uint16 {
	if precision == 16 || precision > 12 {
		return nil
	}
	count := 1 << precision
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
	if !(v > 0) {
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
	if !(v > 0) {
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

// clampPremultipliedRGBA16 钳位16位大端预乘像素行的RGB通道不超过Alpha，保障预乘不变式
// 入参: pix 16位大端RGBA64像素行字节切片
func clampPremultipliedRGBA16(pix []byte) {
	for i := 0; i+8 <= len(pix); i += 8 {
		a := binary.BigEndian.Uint16(pix[i+6:])
		if binary.BigEndian.Uint16(pix[i:]) > a {
			binary.BigEndian.PutUint16(pix[i:], a)
		}
		if binary.BigEndian.Uint16(pix[i+2:]) > a {
			binary.BigEndian.PutUint16(pix[i+2:], a)
		}
		if binary.BigEndian.Uint16(pix[i+4:]) > a {
			binary.BigEndian.PutUint16(pix[i+4:], a)
		}
	}
}

// renderFast8 对无调色板、无颜色变换的无符号8位及以下图像执行零接口装箱直写Pix并行渲染
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFast8(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, workers int, pool *waveletPool) (bool, error) {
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
		return renderFast8General(ctx, dst, raster, plan, workers, pool, minRows)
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
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, workers 并发上限, pool 持久化工作池, minRows 单Goroutine最小行数
// 返回: bool 是否命中快路径, error 错误信息
func renderFast8General(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, workers int, pool *waveletPool, minRows int) (bool, error) {
	if plan.count != 3 {
		return false, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	x0Map := buildComponentXMap(c0, plan.grid, plan.step)
	x1Map := buildComponentXMap(c1, plan.grid, plan.step)
	x2Map := buildComponentXMap(c2, plan.grid, plan.step)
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
	xaMap := buildComponentXMap(ca, plan.grid, plan.step)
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
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFast16(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, workers int, pool *waveletPool) (bool, error) {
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
	minRows := max(16, (colorParallelSamples/4)/max(1, w))
	var luts [3][]uint16
	for i := range plan.count {
		if plan.precisions[i] != 12 {
			luts[i] = makeScale16LUT(plan.precisions[i])
		}
	}
	var alphaLUT []uint16
	if plan.alpha >= 0 && plan.alphaPrec != 12 {
		alphaLUT = makeScale16LUT(plan.alphaPrec)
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
				if w0 == 2 && p0 == 16 {
					simdBswapU16(out, src)
					continue
				}
				if w0 == 2 && p0 == 12 {
					simdScale12ToU16BE(out, src)
					continue
				}
				_ = out[w*2-1]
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
					var g, a uint16
					if p0 == 12 {
						g = scale12ToU16(readRowUnsignedSample(gRow, w0, x))
					} else {
						g = scaleSample16(readRowUnsignedSample(gRow, w0, x), p0, lut0)
					}
					if pa == 12 {
						a = scale12ToU16(readRowUnsignedSample(aRow, wa, x))
					} else {
						a = scaleSample16(readRowUnsignedSample(aRow, wa, x), pa, alphaLUT)
					}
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
				if w0 == 2 && w1 == 2 && w2 == 2 && p0 == 16 && p1 == 16 && p2 == 16 {
					simdPackRGBU16ToRGBA64Opaque(out, rRow, gRow, bRow)
					continue
				}
				if w0 == 2 && w1 == 2 && w2 == 2 && p0 == 12 && p1 == 12 && p2 == 12 {
					simdPackRGB12ToRGBA64Opaque(out, rRow, gRow, bRow)
					continue
				}
				_ = out[w*8-1]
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
					var rv, gv, bv uint16
					if p0 == 12 {
						rv = scale12ToU16(readRowUnsignedSample(rRow, w0, x))
					} else {
						rv = scaleSample16(readRowUnsignedSample(rRow, w0, x), p0, lut0)
					}
					if p1 == 12 {
						gv = scale12ToU16(readRowUnsignedSample(gRow, w1, x))
					} else {
						gv = scaleSample16(readRowUnsignedSample(gRow, w1, x), p1, lut1)
					}
					if p2 == 12 {
						bv = scale12ToU16(readRowUnsignedSample(bRow, w2, x))
					} else {
						bv = scaleSample16(readRowUnsignedSample(bRow, w2, x), p2, lut2)
					}
					binary.BigEndian.PutUint16(out[off:], rv)
					binary.BigEndian.PutUint16(out[off+2:], gv)
					binary.BigEndian.PutUint16(out[off+4:], bv)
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
			if w0 == 2 && w1 == 2 && w2 == 2 && wa == 2 && p0 == 16 && p1 == 16 && p2 == 16 && pa == 16 {
				simdPackRGBAU16ToRGBA64(out, rRow, gRow, bRow, aRow)
				if plan.premultiplied {
					clampPremultipliedRGBA16(out)
				}
				continue
			}
			if w0 == 2 && w1 == 2 && w2 == 2 && wa == 2 && p0 == 12 && p1 == 12 && p2 == 12 && pa == 12 {
				simdPackRGBA12ToRGBA64(out, rRow, gRow, bRow, aRow)
				if plan.premultiplied {
					clampPremultipliedRGBA16(out)
				}
				continue
			}
			_ = out[w*8-1]
			for x := range w {
				var r, g, b, a uint16
				if p0 == 12 {
					r = scale12ToU16(readRowUnsignedSample(rRow, w0, x))
				} else {
					r = scaleSample16(readRowUnsignedSample(rRow, w0, x), p0, lut0)
				}
				if p1 == 12 {
					g = scale12ToU16(readRowUnsignedSample(gRow, w1, x))
				} else {
					g = scaleSample16(readRowUnsignedSample(gRow, w1, x), p1, lut1)
				}
				if p2 == 12 {
					b = scale12ToU16(readRowUnsignedSample(bRow, w2, x))
				} else {
					b = scaleSample16(readRowUnsignedSample(bRow, w2, x), p2, lut2)
				}
				if pa == 12 {
					a = scale12ToU16(readRowUnsignedSample(aRow, wa, x))
				} else {
					a = scaleSample16(readRowUnsignedSample(aRow, wa, x), pa, alphaLUT)
				}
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
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFastSYCC(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, workers int, pool *waveletPool) (bool, error) {
	if plan.space != ColorSYCC || plan.icc != nil || plan.premultiplied || len(raster.info.Mapping) != 0 || len(raster.info.Palette) != 0 {
		return false, nil
	}
	w, h := plan.grid.Dx(), plan.grid.Dy()
	if w == 0 || h == 0 {
		return true, ctx.Err()
	}
	c0, c1, c2 := &raster.components[plan.colors[0]], &raster.components[plan.colors[1]], &raster.components[plan.colors[2]]
	cbOff, crOff := plan.cbOffset, plan.crOffset
	minRows := max(16, (colorParallelSamples/2)/max(1, w))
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
	x0Map := buildComponentXMap(c0, plan.grid, plan.step)
	x1Map := buildComponentXMap(c1, plan.grid, plan.step)
	x2Map := buildComponentXMap(c2, plan.grid, plan.step)
	var ca *Component
	var xaMap []int
	var alphaLUT16 []uint16
	if plan.alpha >= 0 {
		ca = &raster.components[plan.alpha]
		xaMap = buildComponentXMap(ca, plan.grid, plan.step)
		if plan.wide {
			alphaLUT16 = makeScale16LUT(plan.alphaPrec)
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
// 入参: ctx 上下文, dst 输出像素缓冲, raster 原始图像, plan 显示参数, workers 并发上限, pool 持久化工作池，可为nil
// 返回: bool 是否命中快路径, error 错误信息
func renderFastICC(ctx context.Context, dst []byte, raster *Raster, plan displayPlan, workers int, pool *waveletPool) (bool, error) {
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
	minRows := max(8, (colorParallelSamples/4)/max(1, w))
	var ca *Component
	var xaMap []int
	var alphaLUT16 []uint16
	alphaScale := int64(1)<<plan.alphaPrec - 1
	directAlpha := false
	if plan.alpha >= 0 {
		ca = &raster.components[plan.alpha]
		directAlpha = plan.step == 1 && ca.info.XStep == 1 && ca.info.YStep == 1 && ca.info.XOffset == 0 && ca.info.YOffset == 0 && plan.grid.In(ca.storage)
		if !directAlpha {
			xaMap = buildComponentXMap(ca, plan.grid, plan.step)
		}
		if plan.wide {
			alphaLUT16 = makeScale16LUT(plan.alphaPrec)
		}
	}
	if plan.count == 1 {
		c0 := &raster.components[plan.colors[0]]
		direct0 := plan.step == 1 && c0.info.XStep == 1 && c0.info.YStep == 1 && c0.info.XOffset == 0 && c0.info.YOffset == 0 && plan.grid.In(c0.storage)
		var x0Map []int
		if !direct0 {
			x0Map = buildComponentXMap(c0, plan.grid, plan.step)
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
		x0Map = buildComponentXMap(c0, plan.grid, plan.step)
	}
	if !direct1 {
		x1Map = buildComponentXMap(c1, plan.grid, plan.step)
	}
	if !direct2 {
		x2Map = buildComponentXMap(c2, plan.grid, plan.step)
	}
	p0, p1, p2 := plan.precisions[0], plan.precisions[1], plan.precisions[2]
	s0, s1, s2 := plan.signed[0], plan.signed[1], plan.signed[2]
	w0, w1, w2 := c0.width, c1.width, c2.width
	inv0 := 1.0 / float64(int64(1)<<p0-1)
	inv1 := 1.0 / float64(int64(1)<<p1-1)
	inv2 := 1.0 / float64(int64(1)<<p2-1)
	lut0, lut1, lut2 := icc.input[0], icc.input[1], icc.input[2]
	curve0, curve1, curve2 := icc.curves[0], icc.curves[1], icc.curves[2]
	mat := [9]float64{
		icc.matrix[0][0], icc.matrix[0][1], icc.matrix[0][2],
		icc.matrix[1][0], icc.matrix[1][1], icc.matrix[1][2],
		icc.matrix[2][0], icc.matrix[2][1], icc.matrix[2][2],
	}
	rowBytes0, rowBytes1, rowBytes2 := c0.storage.Dx()*w0, c1.storage.Dx()*w1, c2.storage.Dx()*w2
	xShift0, xShift1, xShift2 := plan.grid.Min.X-c0.storage.Min.X, plan.grid.Min.X-c1.storage.Min.X, plan.grid.Min.X-c2.storage.Min.X
	var rowBytesA, xShiftA int
	if ca != nil {
		rowBytesA = ca.storage.Dx() * ca.width
		xShiftA = plan.grid.Min.X - ca.storage.Min.X
	}
	fastDirectAll := direct0 && direct1 && direct2 && !s0 && !s1 && !s2 && len(lut0) > 0 && len(lut1) > 0 && len(lut2) > 0 && ca == nil
	err := runStripeWorkersWithPool(ctx, pool, workers, h, minRows, true, func(wctx context.Context, start, end int) error {
		var inR, inG, inB, outR, outG, outB [64]float64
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
				for x0 := 0; x0 < w; x0 += len(inR) {
					n := min(len(inR), w-x0)
					for i := range n {
						x := x0 + i
						inR[i] = lut0[min(int(rRow[x]), m0)]
						inG[i] = lut1[min(int(gRow[x]), m1)]
						inB[i] = lut2[min(int(bRow[x]), m2)]
					}
					simdICCMatrix3x3F64(outR[:n], outG[:n], outB[:n], inR[:n], inG[:n], inB[:n], &mat)
					quantizeSRGBChunk255(out[x0*4:(x0+n)*4], outR[:n], outG[:n], outB[:n])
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
				for x0 := 0; x0 < w; x0 += len(inR) {
					n := min(len(inR), w-x0)
					for i := range n {
						so := (x0 + i) * 2
						inR[i] = lut0[min(int(binary.LittleEndian.Uint16(rRow[so:])), m0)]
						inG[i] = lut1[min(int(binary.LittleEndian.Uint16(gRow[so:])), m1)]
						inB[i] = lut2[min(int(binary.LittleEndian.Uint16(bRow[so:])), m2)]
					}
					simdICCMatrix3x3F64(outR[:n], outG[:n], outB[:n], inR[:n], inG[:n], inB[:n], &mat)
					quantizeSRGBChunk65535(out[x0*8:(x0+n)*8], outR[:n], outG[:n], outB[:n])
				}
				continue
			}
			var rowA []byte
			if ca != nil {
				offA := componentRowOffset(ca, gy)
				rowA = ca.data[offA : offA+rowBytesA]
			}
			for x0 := 0; x0 < w; x0 += len(inR) {
				n := min(len(inR), w-x0)
				for i := range n {
					x := x0 + i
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
					if len(lut0) > 0 {
						inR[i] = lut0[min(int(v0), len(lut0)-1)]
					} else {
						inR[i] = curve0.value(float64(v0) * inv0)
					}
					if len(lut1) > 0 {
						inG[i] = lut1[min(int(v1), len(lut1)-1)]
					} else {
						inG[i] = curve1.value(float64(v1) * inv1)
					}
					if len(lut2) > 0 {
						inB[i] = lut2[min(int(v2), len(lut2)-1)]
					} else {
						inB[i] = curve2.value(float64(v2) * inv2)
					}
				}
				simdICCMatrix3x3F64(outR[:n], outG[:n], outB[:n], inR[:n], inG[:n], inB[:n], &mat)
				for i := range n {
					x := x0 + i
					qr := srgbTransferQuant(outR[i], maxF)
					qg := srgbTransferQuant(outG[i], maxF)
					qb := srgbTransferQuant(outB[i], maxF)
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
// 覆盖8位/16位灰度与sRGB、4:4:4/4:2:2/4:2:0 sYCC以及无子采样受限矩阵/灰度ICC路径
// 入参: info 降分辨率后的图像信息, plan 显示参数
// 返回: bool 是否可直接按瓦片写入目标标准图像
func canDirectDisplay(info Info, plan displayPlan) bool {
	if plan.step != 1 || len(info.Mapping) != 0 || len(info.Palette) != 0 {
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
		if c.Signed || c.Precision < 1 || c.Precision > 16 || c.XOffset != 0 || c.YOffset != 0 {
			return false
		}
	}
	if plan.icc != nil {
		if plan.premultiplied {
			return false
		}
		for _, c := range info.Components {
			if c.XStep != 1 || c.YStep != 1 {
				return false
			}
		}
		return true
	}
	if plan.space == ColorSYCC {
		if plan.wide || plan.premultiplied {
			return false
		}
		for _, c := range info.Components {
			if c.Precision != 8 {
				return false
			}
		}
		c0, c1, c2 := info.Components[0], info.Components[1], info.Components[2]
		if c0.XStep != 1 || c0.YStep != 1 {
			return false
		}
		if plan.alpha >= 0 {
			ca := info.Components[plan.alpha]
			if ca.XStep != 1 || ca.YStep != 1 {
				return false
			}
		}
		if c1.XStep == 1 && c1.YStep == 1 && c2.XStep == 1 && c2.YStep == 1 {
			return true
		}
		return c1.XStep == 2 && c2.XStep == 2 && c1.YStep == c2.YStep && (c1.YStep == 1 || c1.YStep == 2)
	}
	if plan.space != ColorGray && plan.space != ColorSRGB {
		return false
	}
	for _, c := range info.Components {
		if c.XStep != 1 || c.YStep != 1 {
			return false
		}
		if !plan.wide && c.Precision != 8 {
			return false
		}
	}
	return true
}

// canDirectDisplayTiles 在canDirectDisplay基础上校验子采样多瓦片的色度网格对齐条件
// 入参: index 码流索引, reduce 缩减分辨率级数, info 降分辨率后图像信息, plan 显示参数
// 返回: bool 是否可安全直出
func canDirectDisplayTiles(index *streamIndex, reduce int, info Info, plan displayPlan) bool {
	if !canDirectDisplay(info, plan) {
		return false
	}
	if plan.space != ColorSYCC || info.Components[1].XStep == 1 {
		return true
	}
	if index.columns == 1 && index.rows == 1 {
		return true
	}
	stepX := int64(2) << reduce
	if index.columns > 1 && (int64(index.tileOrigin.X)%stepX != 0 || int64(index.tileSize[0])%stepX != 0) {
		return false
	}
	if info.Components[1].YStep == 2 && index.rows > 1 {
		stepY := int64(2) << reduce
		if int64(index.tileOrigin.Y)%stepY != 0 || int64(index.tileSize[1])%stepY != 0 {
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
	if !(val > 0) {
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
	if !(val > 0) {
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

// sampleToU16Chunk 将无符号1至16位单分量样本行片段裁剪偏移转换为小端uint16字节块
// 入参: dst 目标小端字节切片（长度至少n*2）, src 分量样本, off 起始样本偏移, n 转换元素数, prec 通道精度
func sampleToU16Chunk(dst []byte, src tileSamples, off, n int, prec uint8) {
	offset := int64(1) << (prec - 1)
	maxVal := int64(1)<<prec - 1
	loAdj, hiAdj := -offset, maxVal-offset
	if src.int32s != nil {
		simdStoreComponentI32ToU16(dst[:n*2], src.int32s[off:off+n], int32(loAdj), int32(hiAdj), int32(offset))
		return
	}
	if src.float32s != nil {
		simdStoreComponentF32ToU16(dst[:n*2], src.float32s[off:off+n], 0, float32(maxVal), float32(offset), 0, 0)
		return
	}
	_ = dst[n*2-1]
	if src.integers != nil {
		s := src.integers[off : off+n]
		for i, v := range s {
			if v < loAdj {
				v = loAdj
			} else if v > hiAdj {
				v = hiAdj
			}
			binary.LittleEndian.PutUint16(dst[i*2:], uint16(v+offset))
		}
		return
	}
	s := src.floats[off : off+n]
	fHi, fOff := float64(maxVal), float64(offset)
	for i, v := range s {
		val := v + fOff
		if val < 0 {
			val = 0
		} else if val > fHi {
			val = fHi
		}
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(int64(val+0.5)))
	}
}

// mctToU16Chunk 在栈块内对3分量样本执行RCT/ICT逆变换并裁剪偏移为3个小端uint16字节块
// 入参: d0 R目标小端行, d1 G目标小端行, d2 B目标小端行, s0 亮度样本, s1 蓝差样本, s2 红差样本, off 起始偏移, n 块长度（不大于512）, p0 R精度, p1 G精度, p2 B精度, reversible 是否可逆RCT
// 返回: error 错误信息
func mctToU16Chunk(d0, d1, d2 []byte, s0, s1, s2 tileSamples, off, n int, p0, p1, p2 uint8, reversible bool) error {
	if reversible {
		if s0.int32s != nil {
			var b0, b1, b2 [512]int32
			copy(b0[:n], s0.int32s[off:off+n])
			copy(b1[:n], s1.int32s[off:off+n])
			copy(b2[:n], s2.int32s[off:off+n])
			simdRCTInverseI32(b0[:n], b1[:n], b2[:n])
			sampleToU16Chunk(d0, tileSamples{int32s: b0[:n]}, 0, n, p0)
			sampleToU16Chunk(d1, tileSamples{int32s: b1[:n]}, 0, n, p1)
			sampleToU16Chunk(d2, tileSamples{int32s: b2[:n]}, 0, n, p2)
			return nil
		}
		var b0, b1, b2 [512]int64
		copy(b0[:n], s0.integers[off:off+n])
		copy(b1[:n], s1.integers[off:off+n])
		copy(b2[:n], s2.integers[off:off+n])
		if !simdRCTInverseI64(b0[:n], b1[:n], b2[:n]) {
			return FormatError("component transform arithmetic range")
		}
		sampleToU16Chunk(d0, tileSamples{integers: b0[:n]}, 0, n, p0)
		sampleToU16Chunk(d1, tileSamples{integers: b1[:n]}, 0, n, p1)
		sampleToU16Chunk(d2, tileSamples{integers: b2[:n]}, 0, n, p2)
		return nil
	}
	if s0.float32s != nil {
		var b0, b1, b2 [512]float32
		copy(b0[:n], s0.float32s[off:off+n])
		copy(b1[:n], s1.float32s[off:off+n])
		copy(b2[:n], s2.float32s[off:off+n])
		simdICTInverseF32(b0[:n], b1[:n], b2[:n])
		sampleToU16Chunk(d0, tileSamples{float32s: b0[:n]}, 0, n, p0)
		sampleToU16Chunk(d1, tileSamples{float32s: b1[:n]}, 0, n, p1)
		sampleToU16Chunk(d2, tileSamples{float32s: b2[:n]}, 0, n, p2)
		return nil
	}
	var b0, b1, b2 [512]float64
	copy(b0[:n], s0.floats[off:off+n])
	copy(b1[:n], s1.floats[off:off+n])
	copy(b2[:n], s2.floats[off:off+n])
	simdICTInverseF64(b0[:n], b1[:n], b2[:n])
	sampleToU16Chunk(d0, tileSamples{floats: b0[:n]}, 0, n, p0)
	sampleToU16Chunk(d1, tileSamples{floats: b1[:n]}, 0, n, p1)
	sampleToU16Chunk(d2, tileSamples{floats: b2[:n]}, 0, n, p2)
	return nil
}

// scaleU16Prec 将单个无符号prec位样本缩放到16位满量程，12位优先走无除法精确公式
// 入参: v 原始无符号样本, prec 精度, lut 可选查表
// 返回: uint16 16位满量程样本
func scaleU16Prec(v uint16, prec uint8, lut []uint16) uint16 {
	if prec == 16 {
		return v
	}
	if prec == 12 {
		return scale12ToU16(v)
	}
	return scaleSample16(v, prec, lut)
}

// storeDirectGray16 将高色深单分量灰度瓦片样本单趟融合写入*image.Gray16像素缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source 瓦片样本, workers 并发上限
// 返回: error 错误信息
func storeDirectGray16(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, workers int) error {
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
	p0, lut0 := target.plan.precisions[0], target.scaleLUTs[0]
	minRows := max(16, (colorParallelSamples/4)/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var buf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*2
			for x := 0; x < width; x += 512 {
				n := min(512, width-x)
				sampleToU16Chunk(buf[:n*2], source, srcRowOff+x, n, p0)
				out := target.pix[dstRowOff+x*2 : dstRowOff+(x+n)*2]
				if p0 == 16 {
					simdBswapU16(out, buf[:n*2])
				} else if p0 == 12 {
					simdScale12ToU16BE(out, buf[:n*2])
				} else {
					_ = out[n*2-1]
					for i := range n {
						binary.BigEndian.PutUint16(out[i*2:], scaleSample16(binary.LittleEndian.Uint16(buf[i*2:]), p0, lut0))
					}
				}
			}
		}
		return nil
	})
}

// storeDirectGrayAlpha16 将高色深带透明灰度瓦片样本单趟融合写入RGBA64/NRGBA64缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, graySrc 灰度样本, alphaSrc 透明样本, workers 并发上限
// 返回: error 错误信息
func storeDirectGrayAlpha16(ctx context.Context, pool *waveletPool, target *directDisplayTarget, graySrc, alphaSrc tileSamples, workers int) error {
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
	p0, pa := target.plan.precisions[0], target.plan.alphaPrec
	lut0, lutA := target.scaleLUTs[0], target.scaleLUTs[3]
	premul := target.plan.premultiplied
	minRows := max(16, (colorParallelSamples/4)/max(1, width))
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
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*8
			for x := 0; x < width; x += 512 {
				n := min(512, width-x)
				sampleToU16Chunk(gBuf[:n*2], graySrc, gRowOff+x, n, p0)
				sampleToU16Chunk(aBuf[:n*2], alphaSrc, aRowOff+x, n, pa)
				out := target.pix[dstRowOff+x*8 : dstRowOff+(x+n)*8]
				_ = out[n*8-1]
				for i := range n {
					gv := scaleU16Prec(binary.LittleEndian.Uint16(gBuf[i*2:]), p0, lut0)
					av := scaleU16Prec(binary.LittleEndian.Uint16(aBuf[i*2:]), pa, lutA)
					if premul && gv > av {
						gv = av
					}
					off := i * 8
					binary.BigEndian.PutUint16(out[off:], gv)
					binary.BigEndian.PutUint16(out[off+2:], gv)
					binary.BigEndian.PutUint16(out[off+4:], gv)
					binary.BigEndian.PutUint16(out[off+6:], av)
				}
			}
		}
		return nil
	})
}

// storeDirectGrayAlphaColor16 将高色深带透明灰度瓦片的亮度分量写入RGBA64/NRGBA64的RGB通道
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source 灰度样本, workers 并发上限
// 返回: error 错误信息
func storeDirectGrayAlphaColor16(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, workers int) error {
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
	p0, lut0 := target.plan.precisions[0], target.scaleLUTs[0]
	minRows := max(16, (colorParallelSamples/4)/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var buf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*8
			for x := 0; x < width; x += 512 {
				n := min(512, width-x)
				sampleToU16Chunk(buf[:n*2], source, srcRowOff+x, n, p0)
				out := target.pix[dstRowOff+x*8 : dstRowOff+(x+n)*8]
				_ = out[n*8-1]
				for i := range n {
					gv := scaleU16Prec(binary.LittleEndian.Uint16(buf[i*2:]), p0, lut0)
					off := i * 8
					binary.BigEndian.PutUint16(out[off:], gv)
					binary.BigEndian.PutUint16(out[off+2:], gv)
					binary.BigEndian.PutUint16(out[off+4:], gv)
				}
			}
		}
		return nil
	})
}

// storeDirectChannel16 将高色深单分量写入RGBA64/NRGBA64缓冲的指定通道，可选同时填充不透明Alpha
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source 瓦片样本, channel 通道序号0..3, fillOpaque 是否同时置A为65535, workers 并发上限
// 返回: error 错误信息
func storeDirectChannel16(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, channel int, fillOpaque bool, workers int) error {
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
	var prec uint8
	var lut []uint16
	if channel == 3 {
		prec, lut = target.plan.alphaPrec, target.scaleLUTs[3]
	} else {
		prec, lut = target.plan.precisions[channel], target.scaleLUTs[channel]
	}
	chOff := channel * 2
	premul := channel == 3 && target.plan.premultiplied
	minRows := max(16, (colorParallelSamples/4)/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var buf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*8
			dstRow := target.pix[dstRowOff : dstRowOff+width*8]
			_ = dstRow[width*8-1]
			for x := 0; x < width; x += 512 {
				n := min(512, width-x)
				sampleToU16Chunk(buf[:n*2], source, srcRowOff+x, n, prec)
				out := dstRow[x*8 : (x+n)*8]
				if fillOpaque {
					for i := range n {
						v := scaleU16Prec(binary.LittleEndian.Uint16(buf[i*2:]), prec, lut)
						off := i * 8
						binary.BigEndian.PutUint16(out[off+chOff:], v)
						out[off+6], out[off+7] = 0xff, 0xff
					}
				} else {
					for i := range n {
						v := scaleU16Prec(binary.LittleEndian.Uint16(buf[i*2:]), prec, lut)
						binary.BigEndian.PutUint16(out[i*8+chOff:], v)
					}
				}
			}
			if premul {
				clampPremultipliedRGBA16(dstRow)
			}
		}
		return nil
	})
}

// storeDirectRGB16 将高色深3或4分量sRGB瓦片样本（支持可选MCT与Alpha）通过SIMD单趟融合写入RGBA64/NRGBA64缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, samples 3或4分量瓦片样本, hasAlpha 是否含Alpha分量, mct 是否启用分量变换, reversible 是否可逆RCT, workers 并发上限
// 返回: error 错误信息
func storeDirectRGB16(ctx context.Context, pool *waveletPool, target *directDisplayTarget, samples []tileSamples, hasAlpha, mct, reversible bool, workers int) error {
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
	p0, p1, p2, pa := target.plan.precisions[0], target.plan.precisions[1], target.plan.precisions[2], target.plan.alphaPrec
	lut0, lut1, lut2, lutA := target.scaleLUTs[0], target.scaleLUTs[1], target.scaleLUTs[2], target.scaleLUTs[3]
	all16 := p0 == 16 && p1 == 16 && p2 == 16 && (!hasAlpha || pa == 16)
	all12 := p0 == 12 && p1 == 12 && p2 == 12 && (!hasAlpha || pa == 12)
	premul := hasAlpha && target.plan.premultiplied
	minRows := max(16, (colorParallelSamples/4)/max(1, width))
	pure := !(mct && reversible && s0.integers != nil)
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, pure, func(wctx context.Context, start, end int) error {
		var rBuf, gBuf, bBuf, aBuf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-s0.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*8
			for x := 0; x < width; x += 512 {
				n := min(512, width-x)
				off := srcRowOff + x
				if mct {
					if err := mctToU16Chunk(rBuf[:n*2], gBuf[:n*2], bBuf[:n*2], s0, s1, s2, off, n, p0, p1, p2, reversible); err != nil {
						return err
					}
				} else {
					sampleToU16Chunk(rBuf[:n*2], s0, off, n, p0)
					sampleToU16Chunk(gBuf[:n*2], s1, off, n, p1)
					sampleToU16Chunk(bBuf[:n*2], s2, off, n, p2)
				}
				if hasAlpha {
					sampleToU16Chunk(aBuf[:n*2], samples[3], off, n, pa)
				}
				out := target.pix[dstRowOff+x*8 : dstRowOff+(x+n)*8]
				if all16 {
					if hasAlpha {
						simdPackRGBAU16ToRGBA64(out, rBuf[:n*2], gBuf[:n*2], bBuf[:n*2], aBuf[:n*2])
						if premul {
							clampPremultipliedRGBA16(out)
						}
					} else {
						simdPackRGBU16ToRGBA64Opaque(out, rBuf[:n*2], gBuf[:n*2], bBuf[:n*2])
					}
					continue
				}
				if all12 {
					if hasAlpha {
						simdPackRGBA12ToRGBA64(out, rBuf[:n*2], gBuf[:n*2], bBuf[:n*2], aBuf[:n*2])
						if premul {
							clampPremultipliedRGBA16(out)
						}
					} else {
						simdPackRGB12ToRGBA64Opaque(out, rBuf[:n*2], gBuf[:n*2], bBuf[:n*2])
					}
					continue
				}
				_ = out[n*8-1]
				for i := range n {
					so := i * 2
					rv := scaleU16Prec(binary.LittleEndian.Uint16(rBuf[so:]), p0, lut0)
					gv := scaleU16Prec(binary.LittleEndian.Uint16(gBuf[so:]), p1, lut1)
					bv := scaleU16Prec(binary.LittleEndian.Uint16(bBuf[so:]), p2, lut2)
					av := uint16(65535)
					if hasAlpha {
						av = scaleU16Prec(binary.LittleEndian.Uint16(aBuf[so:]), pa, lutA)
						if premul {
							rv, gv, bv = min(rv, av), min(gv, av), min(bv, av)
						}
					}
					do := i * 8
					binary.BigEndian.PutUint16(out[do:], rv)
					binary.BigEndian.PutUint16(out[do+2:], gv)
					binary.BigEndian.PutUint16(out[do+4:], bv)
					binary.BigEndian.PutUint16(out[do+6:], av)
				}
			}
		}
		return nil
	})
}

// storeDirectSYCCSubsampled 将4:2:0或4:2:2 8位sYCC瓦片的Y样本（及可选Alpha）与已压缩的Cb/Cr字节平面融合直写RGBA/NRGBA缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, ySrc Y样本, hasAlpha 是否含Alpha样本, aSrc Alpha样本, cbData Cb8位字节平面, cbBounds Cb边界, crData Cr8位字节平面, crBounds Cr边界, yShift 垂直子采样位移, workers 并发上限
// 返回: error 错误信息
func storeDirectSYCCSubsampled(ctx context.Context, pool *waveletPool, target *directDisplayTarget, ySrc tileSamples, hasAlpha bool, aSrc tileSamples, cbData []byte, cbBounds image.Rectangle, crData []byte, crBounds image.Rectangle, yShift uint, workers int) error {
	bounds := ySrc.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	yStride := ySrc.bounds.Dx()
	yxShift := bounds.Min.X - ySrc.bounds.Min.X
	var aStride, axShift int
	if hasAlpha {
		aStride = aSrc.bounds.Dx()
		axShift = bounds.Min.X - aSrc.bounds.Min.X
	}
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	gx, yMin := bounds.Min.X, bounds.Min.Y
	s1, s2 := cbBounds.Dx(), crBounds.Dx()
	minX1, maxX1 := cbBounds.Min.X, cbBounds.Max.X-1
	minY1, maxY1 := cbBounds.Min.Y, cbBounds.Max.Y-1
	minX2, maxX2 := crBounds.Min.X, crBounds.Max.X-1
	minY2, maxY2 := crBounds.Min.Y, crBounds.Max.Y-1
	minRows := max(16, (colorParallelSamples/2)/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var yBuf, aBuf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			refY := yMin + dy
			cy1 := max(minY1, min(maxY1, refY>>yShift))
			cy2 := max(minY2, min(maxY2, refY>>yShift))
			cbRow := cbData[(cy1-minY1)*s1 : (cy1-minY1+1)*s1]
			crRow := crData[(cy2-minY2)*s2 : (cy2-minY2+1)*s2]
			yRowOff := (refY-ySrc.bounds.Min.Y)*yStride + yxShift
			var aRowOff int
			if hasAlpha {
				aRowOff = (refY-aSrc.bounds.Min.Y)*aStride + axShift
			}
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			out := target.pix[dstRowOff : dstRowOff+width*4]
			_ = out[width*4-1]
			x := 0
			if gx&1 != 0 {
				sampleToU8Chunk(yBuf[:1], ySrc, yRowOff, 1)
				cx := gx >> 1
				cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
				crv := crRow[max(minX2, min(maxX2, cx))-minX2]
				rv, gv, bv := syccQ16Pixel(yBuf[0], cbv, crv)
				av := uint32(0xff)
				if hasAlpha {
					sampleToU8Chunk(aBuf[:1], aSrc, aRowOff, 1)
					av = uint32(aBuf[0])
				}
				binary.LittleEndian.PutUint32(out[0:], rv|gv<<8|bv<<16|av<<24)
				x = 1
			}
			for x < width {
				chunk := min(len(yBuf), width-x)
				if chunk > 1 && chunk&1 != 0 {
					chunk--
				}
				sampleToU8Chunk(yBuf[:chunk], ySrc, yRowOff+x, chunk)
				if hasAlpha {
					sampleToU8Chunk(aBuf[:chunk], aSrc, aRowOff+x, chunk)
				}
				pairs := chunk >> 1
				done := 0
				if pairs > 0 {
					cx0 := (gx + x) >> 1
					cxLast := cx0 + pairs - 1
					if cx0 >= minX1 && cxLast <= maxX1 && cx0 >= minX2 && cxLast <= maxX2 {
						span := pairs * 2
						if hasAlpha {
							simdSYCC420ToRGBA(out[x*4:(x+span)*4], yBuf[:span], cbRow[cx0-minX1:cx0-minX1+pairs], crRow[cx0-minX2:cx0-minX2+pairs], aBuf[:span])
						} else {
							simdSYCC420ToRGBAOpaque(out[x*4:(x+span)*4], yBuf[:span], cbRow[cx0-minX1:cx0-minX1+pairs], crRow[cx0-minX2:cx0-minX2+pairs])
						}
						done = span
					}
				}
				for i := done; i < chunk; i++ {
					cx := (gx + x + i) >> 1
					cbv := cbRow[max(minX1, min(maxX1, cx))-minX1]
					crv := crRow[max(minX2, min(maxX2, cx))-minX2]
					rv, gv, bv := syccQ16Pixel(yBuf[i], cbv, crv)
					av := uint32(0xff)
					if hasAlpha {
						av = uint32(aBuf[i])
					}
					binary.LittleEndian.PutUint32(out[(x+i)*4:], rv|gv<<8|bv<<16|av<<24)
				}
				x += chunk
			}
		}
		return nil
	})
}

// makeICCGrayLUT 为12位及以下精度灰度ICC预计算端到端sRGB输出查表
// 入参: icc ICC转换参数, prec 灰度分量精度, wide 是否16位输出
// 返回: []byte 8位输出查表, []uint16 16位输出查表
func makeICCGrayLUT(icc *iccTransform, prec uint8, wide bool) ([]byte, []uint16) {
	if prec > 12 {
		return nil, nil
	}
	size := 1 << prec
	lut0 := icc.input[0]
	curve0 := icc.curves[0]
	inv0 := 1.0 / float64(size-1)
	if !wide {
		out := make([]byte, size)
		for i := range size {
			var lin float64
			if len(lut0) > 0 {
				lin = lut0[i]
			} else {
				lin = curve0.value(float64(i) * inv0)
			}
			out[i] = byte(quantizeSRGB8(lin))
		}
		return out, nil
	}
	out := make([]uint16, size)
	for i := range size {
		var lin float64
		if len(lut0) > 0 {
			lin = lut0[i]
		} else {
			lin = curve0.value(float64(i) * inv0)
		}
		out[i] = uint16(srgbTransferQuant(lin, 65535))
	}
	return nil, out
}

// sampleToU16Direct 将无符号1至16位单分量样本直接裁剪偏移写入uint16切片，免除字节打包中转
// 入参: dst 目标uint16切片, src 分量样本, off 起始偏移, n 转换元素数, prec 通道精度
func sampleToU16Direct(dst []uint16, src tileSamples, off, n int, prec uint8) {
	if n == 0 {
		return
	}
	offset := int64(1) << (prec - 1)
	maxVal := int64(1)<<prec - 1
	loAdj, hiAdj := -offset, maxVal-offset
	_ = dst[n-1]
	if src.int32s != nil {
		s := src.int32s[off : off+n]
		lo32, hi32, off32 := int32(loAdj), int32(hiAdj), int32(offset)
		for i, v := range s {
			if v < lo32 {
				v = lo32
			} else if v > hi32 {
				v = hi32
			}
			dst[i] = uint16(v + off32)
		}
		return
	}
	if src.float32s != nil {
		s := src.float32s[off : off+n]
		fHi, fOff := float32(maxVal), float32(offset)
		for i, v := range s {
			val := v + fOff
			if !(val > 0) {
				dst[i] = 0
			} else if val >= fHi {
				dst[i] = uint16(maxVal)
			} else {
				dst[i] = uint16(int32(val + 0.5))
			}
		}
		return
	}
	if src.integers != nil {
		s := src.integers[off : off+n]
		for i, v := range s {
			if v < loAdj {
				v = loAdj
			} else if v > hiAdj {
				v = hiAdj
			}
			dst[i] = uint16(v + offset)
		}
		return
	}
	s := src.floats[off : off+n]
	fHi, fOff := float64(maxVal), float64(offset)
	for i, v := range s {
		val := v + fOff
		if !(val > 0) {
			dst[i] = 0
		} else if val >= fHi {
			dst[i] = uint16(maxVal)
		} else {
			dst[i] = uint16(int64(val + 0.5))
		}
	}
}

// iccLookupFromI32 将无符号int32样本直接施加偏移裁剪并查表或求值映射为线性ICC强度
// 入参: dst 目标float64切片, src 输入int32切片, prec 通道精度, lut 可选预计算输入查表, curve 曲线参数, inv 归一化倒数
func iccLookupFromI32(dst []float64, src []int32, prec uint8, lut []float64, curve iccCurve, inv float64) {
	n := len(src)
	if n == 0 {
		return
	}
	off32 := int32(1) << (prec - 1)
	max32 := int32(1)<<prec - 1
	lo32, hi32 := -off32, max32-off32
	_ = dst[n-1]
	if len(lut) > 0 {
		maxIdx := len(lut) - 1
		for i, v := range src {
			if v < lo32 {
				v = lo32
			} else if v > hi32 {
				v = hi32
			}
			idx := int(v + off32)
			if idx > maxIdx {
				idx = maxIdx
			}
			dst[i] = lut[idx]
		}
		return
	}
	for i, v := range src {
		if v < lo32 {
			v = lo32
		} else if v > hi32 {
			v = hi32
		}
		dst[i] = curve.value(float64(v+off32) * inv)
	}
}

// iccLookupFromF32 将无符号float32样本直接施加偏移裁剪并查表或求值映射为线性ICC强度
// 入参: dst 目标float64切片, src 输入float32切片, prec 通道精度, lut 可选预计算输入查表, curve 曲线参数, inv 归一化倒数
func iccLookupFromF32(dst []float64, src []float32, prec uint8, lut []float64, curve iccCurve, inv float64) {
	n := len(src)
	if n == 0 {
		return
	}
	fOff := float32(int32(1) << (prec - 1))
	maxInt := (1 << prec) - 1
	fHi := float32(maxInt)
	_ = dst[n-1]
	if len(lut) > 0 {
		maxIdx := len(lut) - 1
		vZero, vMax := lut[0], lut[min(maxInt, maxIdx)]
		for i, v := range src {
			val := v + fOff
			if !(val > 0) {
				dst[i] = vZero
			} else if val >= fHi {
				dst[i] = vMax
			} else {
				idx := int(val + 0.5)
				if idx > maxIdx {
					idx = maxIdx
				}
				dst[i] = lut[idx]
			}
		}
		return
	}
	for i, v := range src {
		val := v + fOff
		var idx int
		if !(val > 0) {
			idx = 0
		} else if val >= fHi {
			idx = maxInt
		} else {
			idx = int(val + 0.5)
		}
		dst[i] = curve.value(float64(idx) * inv)
	}
}

// iccLookupFromI64 将无符号int64样本直接施加偏移裁剪并查表或求值映射为线性ICC强度
// 入参: dst 目标float64切片, src 输入int64切片, prec 通道精度, lut 可选预计算输入查表, curve 曲线参数, inv 归一化倒数
func iccLookupFromI64(dst []float64, src []int64, prec uint8, lut []float64, curve iccCurve, inv float64) {
	n := len(src)
	if n == 0 {
		return
	}
	off64 := int64(1) << (prec - 1)
	max64 := int64(1)<<prec - 1
	lo64, hi64 := -off64, max64-off64
	_ = dst[n-1]
	if len(lut) > 0 {
		maxIdx := len(lut) - 1
		for i, v := range src {
			if v < lo64 {
				v = lo64
			} else if v > hi64 {
				v = hi64
			}
			idx := int(v + off64)
			if idx > maxIdx {
				idx = maxIdx
			}
			dst[i] = lut[idx]
		}
		return
	}
	for i, v := range src {
		if v < lo64 {
			v = lo64
		} else if v > hi64 {
			v = hi64
		}
		dst[i] = curve.value(float64(v+off64) * inv)
	}
}

// iccLookupFromF64 将无符号float64样本直接施加偏移裁剪并查表或求值映射为线性ICC强度
// 入参: dst 目标float64切片, src 输入float64切片, prec 通道精度, lut 可选预计算输入查表, curve 曲线参数, inv 归一化倒数
func iccLookupFromF64(dst []float64, src []float64, prec uint8, lut []float64, curve iccCurve, inv float64) {
	n := len(src)
	if n == 0 {
		return
	}
	fOff := float64(int64(1) << (prec - 1))
	maxInt := (1 << prec) - 1
	fHi := float64(maxInt)
	_ = dst[n-1]
	if len(lut) > 0 {
		maxIdx := len(lut) - 1
		vZero, vMax := lut[0], lut[min(maxInt, maxIdx)]
		for i, v := range src {
			val := v + fOff
			if !(val > 0) {
				dst[i] = vZero
			} else if val >= fHi {
				dst[i] = vMax
			} else {
				idx := int(val + 0.5)
				if idx > maxIdx {
					idx = maxIdx
				}
				dst[i] = lut[idx]
			}
		}
		return
	}
	for i, v := range src {
		val := v + fOff
		var idx int
		if !(val > 0) {
			idx = 0
		} else if val >= fHi {
			idx = maxInt
		} else {
			idx = int(val + 0.5)
		}
		dst[i] = curve.value(float64(idx) * inv)
	}
}

// iccLookupSampleChunk 将tileSamples单分量块直接映射为线性ICC强度
// 入参: dst 目标float64切片, src 瓦片样本, off 起始偏移, n 块长度, prec 通道精度, lut 可选输入查表, curve 曲线参数, inv 归一化倒数
func iccLookupSampleChunk(dst []float64, src tileSamples, off, n int, prec uint8, lut []float64, curve iccCurve, inv float64) {
	if src.int32s != nil {
		iccLookupFromI32(dst, src.int32s[off:off+n], prec, lut, curve, inv)
		return
	}
	if src.float32s != nil {
		iccLookupFromF32(dst, src.float32s[off:off+n], prec, lut, curve, inv)
		return
	}
	if src.integers != nil {
		iccLookupFromI64(dst, src.integers[off:off+n], prec, lut, curve, inv)
		return
	}
	iccLookupFromF64(dst, src.floats[off:off+n], prec, lut, curve, inv)
}

// iccLookupMCTChunk 在64元素L1栈块内执行RCT/ICT逆变换并一步映射为三通道线性ICC强度，消除字节中转
// 入参: inR R线性输出, inG G线性输出, inB B线性输出, s0 亮度样本, s1 蓝差样本, s2 红差样本, off 起始偏移, n 块长度（不大于64）, p0 R精度, p1 G精度, p2 B精度, reversible 是否可逆RCT, icc ICC转换参数, inv0 R倒数, inv1 G倒数, inv2 B倒数
// 返回: error 错误信息
func iccLookupMCTChunk(inR, inG, inB []float64, s0, s1, s2 tileSamples, off, n int, p0, p1, p2 uint8, reversible bool, icc *iccTransform, inv0, inv1, inv2 float64) error {
	if reversible {
		if s0.int32s != nil {
			var b0, b1, b2 [64]int32
			copy(b0[:n], s0.int32s[off:off+n])
			copy(b1[:n], s1.int32s[off:off+n])
			copy(b2[:n], s2.int32s[off:off+n])
			simdRCTInverseI32(b0[:n], b1[:n], b2[:n])
			iccLookupFromI32(inR, b0[:n], p0, icc.input[0], icc.curves[0], inv0)
			iccLookupFromI32(inG, b1[:n], p1, icc.input[1], icc.curves[1], inv1)
			iccLookupFromI32(inB, b2[:n], p2, icc.input[2], icc.curves[2], inv2)
			return nil
		}
		var b0, b1, b2 [64]int64
		copy(b0[:n], s0.integers[off:off+n])
		copy(b1[:n], s1.integers[off:off+n])
		copy(b2[:n], s2.integers[off:off+n])
		if !simdRCTInverseI64(b0[:n], b1[:n], b2[:n]) {
			return FormatError("component transform arithmetic range")
		}
		iccLookupFromI64(inR, b0[:n], p0, icc.input[0], icc.curves[0], inv0)
		iccLookupFromI64(inG, b1[:n], p1, icc.input[1], icc.curves[1], inv1)
		iccLookupFromI64(inB, b2[:n], p2, icc.input[2], icc.curves[2], inv2)
		return nil
	}
	if s0.float32s != nil {
		var b0, b1, b2 [64]float32
		copy(b0[:n], s0.float32s[off:off+n])
		copy(b1[:n], s1.float32s[off:off+n])
		copy(b2[:n], s2.float32s[off:off+n])
		simdICTInverseF32(b0[:n], b1[:n], b2[:n])
		iccLookupFromF32(inR, b0[:n], p0, icc.input[0], icc.curves[0], inv0)
		iccLookupFromF32(inG, b1[:n], p1, icc.input[1], icc.curves[1], inv1)
		iccLookupFromF32(inB, b2[:n], p2, icc.input[2], icc.curves[2], inv2)
		return nil
	}
	var b0, b1, b2 [64]float64
	copy(b0[:n], s0.floats[off:off+n])
	copy(b1[:n], s1.floats[off:off+n])
	copy(b2[:n], s2.floats[off:off+n])
	simdICTInverseF64(b0[:n], b1[:n], b2[:n])
	iccLookupFromF64(inR, b0[:n], p0, icc.input[0], icc.curves[0], inv0)
	iccLookupFromF64(inG, b1[:n], p1, icc.input[1], icc.curves[1], inv1)
	iccLookupFromF64(inB, b2[:n], p2, icc.input[2], icc.curves[2], inv2)
	return nil
}

// storeDirectICCGray 将灰度受限ICC瓦片样本单趟融合写入Gray/Gray16/NRGBA/NRGBA64缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, graySrc 灰度样本, hasAlpha 是否含Alpha样本, alphaSrc Alpha样本, workers 并发上限
// 返回: error 错误信息
func storeDirectICCGray(ctx context.Context, pool *waveletPool, target *directDisplayTarget, graySrc tileSamples, hasAlpha bool, alphaSrc tileSamples, workers int) error {
	bounds := graySrc.bounds.Intersect(target.grid)
	if bounds.Empty() {
		return ctx.Err()
	}
	width, height := bounds.Dx(), bounds.Dy()
	gStride := graySrc.bounds.Dx()
	gxShift := bounds.Min.X - graySrc.bounds.Min.X
	var aStride, axShift int
	if hasAlpha {
		aStride = alphaSrc.bounds.Dx()
		axShift = bounds.Min.X - alphaSrc.bounds.Min.X
	}
	dstBaseX := bounds.Min.X - target.grid.Min.X
	dstBaseY := bounds.Min.Y - target.grid.Min.Y
	yMin := bounds.Min.Y
	icc := target.plan.icc
	p0, pa := target.plan.precisions[0], target.plan.alphaPrec
	inv0 := 1.0 / float64(int64(1)<<p0-1)
	lut0, curve0 := icc.input[0], icc.curves[0]
	wide := target.plan.wide
	bpp := target.plan.bytesPerPixel
	alphaScale := int64(1)<<pa - 1
	lutA := target.scaleLUTs[3]
	grayLUT8, grayLUT16 := makeICCGrayLUT(icc, p0, wide)
	minRows := max(8, (colorParallelSamples/4)/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var gBuf, aBuf [256]uint16
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			y := yMin + dy
			gRowOff := (y-graySrc.bounds.Min.Y)*gStride + gxShift
			var aRowOff int
			if hasAlpha {
				aRowOff = (y-alphaSrc.bounds.Min.Y)*aStride + axShift
			}
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*bpp
			for x := 0; x < width; x += 256 {
				n := min(256, width-x)
				sampleToU16Direct(gBuf[:n], graySrc, gRowOff+x, n, p0)
				if hasAlpha {
					sampleToU16Direct(aBuf[:n], alphaSrc, aRowOff+x, n, pa)
				}
				out := target.pix[dstRowOff+x*bpp : dstRowOff+(x+n)*bpp]
				_ = out[n*bpp-1]
				if target.plan.alpha < 0 {
					if !wide {
						if grayLUT8 != nil {
							for i := range n {
								out[i] = grayLUT8[gBuf[i]]
							}
							continue
						}
						for i := range n {
							v0 := int(gBuf[i])
							var lin float64
							if len(lut0) > 0 {
								lin = lut0[min(v0, len(lut0)-1)]
							} else {
								lin = curve0.value(float64(v0) * inv0)
							}
							out[i] = byte(quantizeSRGB8(lin))
						}
						continue
					}
					if grayLUT16 != nil {
						for i := range n {
							binary.BigEndian.PutUint16(out[i*2:], grayLUT16[gBuf[i]])
						}
						continue
					}
					for i := range n {
						v0 := int(gBuf[i])
						var lin float64
						if len(lut0) > 0 {
							lin = lut0[min(v0, len(lut0)-1)]
						} else {
							lin = curve0.value(float64(v0) * inv0)
						}
						binary.BigEndian.PutUint16(out[i*2:], uint16(srgbTransferQuant(lin, 65535)))
					}
					continue
				}
				if !wide {
					for i := range n {
						var q uint32
						if grayLUT8 != nil {
							q = uint32(grayLUT8[gBuf[i]])
						} else {
							v0 := int(gBuf[i])
							var lin float64
							if len(lut0) > 0 {
								lin = lut0[min(v0, len(lut0)-1)]
							} else {
								lin = curve0.value(float64(v0) * inv0)
							}
							q = quantizeSRGB8(lin)
						}
						av := uint32(255)
						if hasAlpha {
							a := int64(aBuf[i])
							if alphaScale != 255 {
								a = (a*255 + alphaScale/2) / alphaScale
							}
							av = uint32(a)
						}
						binary.LittleEndian.PutUint32(out[i*4:], q*0x00010101|av<<24)
					}
					continue
				}
				for i := range n {
					var g16 uint16
					if grayLUT16 != nil {
						g16 = grayLUT16[gBuf[i]]
					} else {
						v0 := int(gBuf[i])
						var lin float64
						if len(lut0) > 0 {
							lin = lut0[min(v0, len(lut0)-1)]
						} else {
							lin = curve0.value(float64(v0) * inv0)
						}
						g16 = uint16(srgbTransferQuant(lin, 65535))
					}
					av := uint16(65535)
					if hasAlpha {
						av = scaleU16Prec(aBuf[i], pa, lutA)
					}
					off := i * 8
					binary.BigEndian.PutUint16(out[off:], g16)
					binary.BigEndian.PutUint16(out[off+2:], g16)
					binary.BigEndian.PutUint16(out[off+4:], g16)
					binary.BigEndian.PutUint16(out[off+6:], av)
				}
			}
		}
		return nil
	})
}

// storeDirectICCRGB 将3或4分量受限矩阵ICC瓦片样本（支持可选MCT与Alpha）经零字节中转查表、SIMD 3x3矩阵核与批量sRGB量化直写目标缓冲
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, samples 3或4分量瓦片样本, hasAlpha 是否含Alpha样本, mct 是否启用分量变换, reversible 是否可逆RCT, workers 并发上限
// 返回: error 错误信息
func storeDirectICCRGB(ctx context.Context, pool *waveletPool, target *directDisplayTarget, samples []tileSamples, hasAlpha, mct, reversible bool, workers int) error {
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
	icc := target.plan.icc
	p0, p1, p2, pa := target.plan.precisions[0], target.plan.precisions[1], target.plan.precisions[2], target.plan.alphaPrec
	inv0 := 1.0 / float64(int64(1)<<p0-1)
	inv1 := 1.0 / float64(int64(1)<<p1-1)
	inv2 := 1.0 / float64(int64(1)<<p2-1)
	lut0, lut1, lut2 := icc.input[0], icc.input[1], icc.input[2]
	curve0, curve1, curve2 := icc.curves[0], icc.curves[1], icc.curves[2]
	mat := [9]float64{
		icc.matrix[0][0], icc.matrix[0][1], icc.matrix[0][2],
		icc.matrix[1][0], icc.matrix[1][1], icc.matrix[1][2],
		icc.matrix[2][0], icc.matrix[2][1], icc.matrix[2][2],
	}
	wide := target.plan.wide
	bpp := target.plan.bytesPerPixel
	lutA := target.scaleLUTs[3]
	minRows := max(8, (colorParallelSamples/4)/max(1, width))
	pure := !(mct && reversible && s0.integers != nil)
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, pure, func(wctx context.Context, start, end int) error {
		var aBuf [64]uint16
		var inR, inG, inB, outR, outG, outB [64]float64
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-s0.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*bpp
			for x := 0; x < width; x += 64 {
				n := min(64, width-x)
				off := srcRowOff + x
				if mct {
					if err := iccLookupMCTChunk(inR[:n], inG[:n], inB[:n], s0, s1, s2, off, n, p0, p1, p2, reversible, icc, inv0, inv1, inv2); err != nil {
						return err
					}
				} else {
					iccLookupSampleChunk(inR[:n], s0, off, n, p0, lut0, curve0, inv0)
					iccLookupSampleChunk(inG[:n], s1, off, n, p1, lut1, curve1, inv1)
					iccLookupSampleChunk(inB[:n], s2, off, n, p2, lut2, curve2, inv2)
				}
				simdICCMatrix3x3F64(outR[:n], outG[:n], outB[:n], inR[:n], inG[:n], inB[:n], &mat)
				out := target.pix[dstRowOff+x*bpp : dstRowOff+(x+n)*bpp]
				if !wide {
					if !hasAlpha {
						quantizeSRGBChunk255(out, outR[:n], outG[:n], outB[:n])
						continue
					}
					sampleToU16Direct(aBuf[:n], samples[3], off, n, pa)
					quantizeSRGBChunk255Alpha(out, outR[:n], outG[:n], outB[:n], aBuf[:n], pa)
					continue
				}
				if !hasAlpha {
					quantizeSRGBChunk65535(out, outR[:n], outG[:n], outB[:n])
					continue
				}
				sampleToU16Direct(aBuf[:n], samples[3], off, n, pa)
				quantizeSRGBChunk65535Alpha(out, outR[:n], outG[:n], outB[:n], aBuf[:n], pa, lutA)
			}
		}
		return nil
	})
}

// storeDirectAlphaOnly8 将8位及以下精度的Alpha瓦片样本写入RGBA/NRGBA目标缓冲的Alpha字节
// 入参: ctx 上下文, pool 可复用工作池, target 直写目标, source Alpha瓦片样本, workers 并发上限
// 返回: error 错误信息
func storeDirectAlphaOnly8(ctx context.Context, pool *waveletPool, target *directDisplayTarget, source tileSamples, workers int) error {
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
	pa := target.plan.alphaPrec
	lut := &scale8Tables[pa]
	minRows := max(16, colorParallelSamples/max(1, width))
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		var buf [1024]byte
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			srcRowOff := (yMin+dy-source.bounds.Min.Y)*srcStride + xShiftSrc
			dstRowOff := (dstBaseY+dy)*target.stride + dstBaseX*4
			out := target.pix[dstRowOff : dstRowOff+width*4]
			_ = out[width*4-1]
			for x := 0; x < width; x += 512 {
				n := min(512, width-x)
				sampleToU16Chunk(buf[:n*2], source, srcRowOff+x, n, pa)
				for i := range n {
					out[(x+i)*4+3] = lut[min(int(binary.LittleEndian.Uint16(buf[i*2:])), 255)]
				}
			}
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

// srgbTransferQuantSlow 在查表误差临界区精确调用math.Pow量化sRGB样本，保障0 LSB误差
// 入参: value 线性强度, scale 目标满量程
// 返回: int64 量化整数值
func srgbTransferQuantSlow(value, scale float64) int64 {
	return int64((1.055*math.Pow(value, 1/2.4)-0.055)*scale + 0.5)
}

// srgbTransferQuant 使用分段查表加安全边界回退将线性强度量化到目标范围，与精确math.Pow保持0 LSB误差
// 入参: value 线性强度, scale 目标满量程
// 返回: int64 量化整数值
func srgbTransferQuant(value, scale float64) int64 {
	if !(value > 0) || !(scale > 0) {
		return 0
	}
	if value >= 1 {
		return int64(scale + 0.5)
	}
	if value <= srgbLinearCut {
		return int64(12.92*value*scale + 0.5)
	}
	var lut float64
	if value < srgbSeg1End {
		pos := (value - srgbLinearCut) * srgbSeg1Scale
		idx := int(pos)
		lo := srgbTables.seg1[idx]
		lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
	} else if value < srgbSeg2End {
		pos := (value - srgbSeg1End) * srgbSeg2Scale
		idx := int(pos)
		lo := srgbTables.seg2[idx]
		lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
	} else {
		pos := (value - srgbSeg2End) * srgbSeg3Scale
		idx := int(pos)
		lo := srgbTables.seg3[idx]
		lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
	}
	scaled := lut * scale
	q := int64(scaled + 0.5)
	diff := scaled - float64(q)
	safe := 0.5 - srgbLUTErrBound*scale
	if diff < safe && diff > -safe {
		return q
	}
	return srgbTransferQuantSlow(value, scale)
}

// makeSRGB8FastTables 预计算8位sRGB精确到1 ULP的临界阈值与4096等距基础查表
// 返回: srgb8FastTables 8位精确查表
func makeSRGB8FastTables() srgb8FastTables {
	var t srgb8FastTables
	exact := func(v float64) int64 {
		if !(v > 0) {
			return 0
		}
		if v >= 1 {
			return 255
		}
		if v <= srgbLinearCut {
			return int64(12.92*v*255 + 0.5)
		}
		return int64((1.055*math.Pow(v, 1/2.4)-0.055)*255 + 0.5)
	}
	hiBits := math.Float64bits(1.0)
	loBits := math.Float64bits(0.0)
	for q := range 255 {
		want := int64(q + 1)
		l, r := loBits, hiBits
		for l < r {
			m := l + (r-l)/2
			if exact(math.Float64frombits(m)) >= want {
				r = m
			} else {
				l = m + 1
			}
		}
		t.edge[q] = math.Float64frombits(l)
		loBits = l
	}
	t.edge[255] = 2.0
	for k := range len(t.base) {
		t.base[k] = uint8(exact(float64(k) / 4096.0))
	}
	return t
}

// quantizeSRGB8 通过6KB精确查表将线性强度量化为0至255整数，与math.Pow保持0 LSB误差
// 入参: v 线性强度
// 返回: uint32 8位sRGB整数
func quantizeSRGB8(v float64) uint32 {
	if !(v > 0) {
		return 0
	}
	if v >= 1 {
		return 255
	}
	q := uint32(srgb8Tables.base[int(v*4096)])
	if v >= srgb8Tables.edge[q] {
		q++
	}
	return q
}

// quantizeSRGBChunk255 将一段线性sRGB浮点块批量量化为不透明小端RGBA像素，优先走SIMD零分支快路
// 入参: dst 目标RGBA行字节, r R线性强度块, g G线性强度块, b B线性强度块
func quantizeSRGBChunk255(dst []byte, r, g, b []float64) {
	simdQuantizeSRGBChunk255(dst, r, g, b)
}

// quantizeSRGBChunk255Alpha 将一段线性sRGB浮点块与Alpha通道批量量化为8位NRGBA像素
// 入参: dst 目标NRGBA行字节, r R线性强度块, g G线性强度块, b B线性强度块, a Alpha无符号样本块, pa Alpha精度
func quantizeSRGBChunk255Alpha(dst []byte, r, g, b []float64, a []uint16, pa uint8) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	base := &srgb8Tables.base
	edge := &srgb8Tables.edge
	alphaScale := int64(1)<<pa - 1
	for i := range n {
		vr := r[i]
		var qr uint32
		if !(vr > 0) {
			qr = 0
		} else if vr >= 1 {
			qr = 255
		} else {
			qr = uint32(base[int(vr*4096)])
			if vr >= edge[qr] {
				qr++
			}
		}
		vg := g[i]
		var qg uint32
		if !(vg > 0) {
			qg = 0
		} else if vg >= 1 {
			qg = 255
		} else {
			qg = uint32(base[int(vg*4096)])
			if vg >= edge[qg] {
				qg++
			}
		}
		vb := b[i]
		var qb uint32
		if !(vb > 0) {
			qb = 0
		} else if vb >= 1 {
			qb = 255
		} else {
			qb = uint32(base[int(vb*4096)])
			if vb >= edge[qb] {
				qb++
			}
		}
		av := int64(a[i])
		if alphaScale != 255 {
			av = (av*255 + alphaScale/2) / alphaScale
		}
		binary.LittleEndian.PutUint32(dst[i*4:], qr|qg<<8|qb<<16|uint32(av)<<24)
	}
}

// quantizeSRGBChunk65535Alpha 将一段线性sRGB浮点块与Alpha通道批量量化为大端NRGBA64像素
// 入参: dst 目标NRGBA64行字节, r R线性强度块, g G线性强度块, b B线性强度块, a Alpha无符号样本块, pa Alpha精度, lutA 可选Alpha缩放查表
func quantizeSRGBChunk65535Alpha(dst []byte, r, g, b []float64, a []uint16, pa uint8, lutA []uint16) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	const scale = 65535.0
	const safe = 0.5 - srgbLUTErrBound*scale
	for i := range n {
		off := i * 8
		vr := r[i]
		var qr uint16
		if !(vr > 0) {
			qr = 0
		} else if vr >= 1 {
			qr = 65535
		} else if vr <= srgbLinearCut {
			qr = uint16(12.92*vr*scale + 0.5)
		} else {
			var lut float64
			if vr < srgbSeg1End {
				pos := (vr - srgbLinearCut) * srgbSeg1Scale
				idx := int(pos)
				lo := srgbTables.seg1[idx]
				lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
			} else if vr < srgbSeg2End {
				pos := (vr - srgbSeg1End) * srgbSeg2Scale
				idx := int(pos)
				lo := srgbTables.seg2[idx]
				lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
			} else {
				pos := (vr - srgbSeg2End) * srgbSeg3Scale
				idx := int(pos)
				lo := srgbTables.seg3[idx]
				lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
			}
			scaled := lut * scale
			q := int64(scaled + 0.5)
			diff := scaled - float64(q)
			if diff < safe && diff > -safe {
				qr = uint16(q)
			} else {
				qr = uint16(srgbTransferQuantSlow(vr, scale))
			}
		}
		vg := g[i]
		var qg uint16
		if !(vg > 0) {
			qg = 0
		} else if vg >= 1 {
			qg = 65535
		} else if vg <= srgbLinearCut {
			qg = uint16(12.92*vg*scale + 0.5)
		} else {
			var lut float64
			if vg < srgbSeg1End {
				pos := (vg - srgbLinearCut) * srgbSeg1Scale
				idx := int(pos)
				lo := srgbTables.seg1[idx]
				lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
			} else if vg < srgbSeg2End {
				pos := (vg - srgbSeg1End) * srgbSeg2Scale
				idx := int(pos)
				lo := srgbTables.seg2[idx]
				lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
			} else {
				pos := (vg - srgbSeg2End) * srgbSeg3Scale
				idx := int(pos)
				lo := srgbTables.seg3[idx]
				lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
			}
			scaled := lut * scale
			q := int64(scaled + 0.5)
			diff := scaled - float64(q)
			if diff < safe && diff > -safe {
				qg = uint16(q)
			} else {
				qg = uint16(srgbTransferQuantSlow(vg, scale))
			}
		}
		vb := b[i]
		var qb uint16
		if !(vb > 0) {
			qb = 0
		} else if vb >= 1 {
			qb = 65535
		} else if vb <= srgbLinearCut {
			qb = uint16(12.92*vb*scale + 0.5)
		} else {
			var lut float64
			if vb < srgbSeg1End {
				pos := (vb - srgbLinearCut) * srgbSeg1Scale
				idx := int(pos)
				lo := srgbTables.seg1[idx]
				lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
			} else if vb < srgbSeg2End {
				pos := (vb - srgbSeg1End) * srgbSeg2Scale
				idx := int(pos)
				lo := srgbTables.seg2[idx]
				lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
			} else {
				pos := (vb - srgbSeg2End) * srgbSeg3Scale
				idx := int(pos)
				lo := srgbTables.seg3[idx]
				lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
			}
			scaled := lut * scale
			q := int64(scaled + 0.5)
			diff := scaled - float64(q)
			if diff < safe && diff > -safe {
				qb = uint16(q)
			} else {
				qb = uint16(srgbTransferQuantSlow(vb, scale))
			}
		}
		binary.BigEndian.PutUint16(dst[off:], qr)
		binary.BigEndian.PutUint16(dst[off+2:], qg)
		binary.BigEndian.PutUint16(dst[off+4:], qb)
		binary.BigEndian.PutUint16(dst[off+6:], scaleU16Prec(a[i], pa, lutA))
	}
}

// quantizeSRGBChunk65535 将一段线性sRGB浮点块批量量化为不透明大端RGBA64像素，免除逐通道函数调用开销
// 入参: dst 目标RGBA64行字节, r R线性强度块, g G线性强度块, b B线性强度块
func quantizeSRGBChunk65535(dst []byte, r, g, b []float64) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = g[n-1]
	_ = b[n-1]
	const scale = 65535.0
	const safe = 0.5 - srgbLUTErrBound*scale
	for i := range n {
		off := i * 8
		vr := r[i]
		var qr uint16
		if !(vr > 0) {
			qr = 0
		} else if vr >= 1 {
			qr = 65535
		} else if vr <= srgbLinearCut {
			qr = uint16(12.92*vr*scale + 0.5)
		} else {
			var lut float64
			if vr < srgbSeg1End {
				pos := (vr - srgbLinearCut) * srgbSeg1Scale
				idx := int(pos)
				lo := srgbTables.seg1[idx]
				lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
			} else if vr < srgbSeg2End {
				pos := (vr - srgbSeg1End) * srgbSeg2Scale
				idx := int(pos)
				lo := srgbTables.seg2[idx]
				lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
			} else {
				pos := (vr - srgbSeg2End) * srgbSeg3Scale
				idx := int(pos)
				lo := srgbTables.seg3[idx]
				lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
			}
			scaled := lut * scale
			q := int64(scaled + 0.5)
			diff := scaled - float64(q)
			if diff < safe && diff > -safe {
				qr = uint16(q)
			} else {
				qr = uint16(srgbTransferQuantSlow(vr, scale))
			}
		}
		vg := g[i]
		var qg uint16
		if !(vg > 0) {
			qg = 0
		} else if vg >= 1 {
			qg = 65535
		} else if vg <= srgbLinearCut {
			qg = uint16(12.92*vg*scale + 0.5)
		} else {
			var lut float64
			if vg < srgbSeg1End {
				pos := (vg - srgbLinearCut) * srgbSeg1Scale
				idx := int(pos)
				lo := srgbTables.seg1[idx]
				lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
			} else if vg < srgbSeg2End {
				pos := (vg - srgbSeg1End) * srgbSeg2Scale
				idx := int(pos)
				lo := srgbTables.seg2[idx]
				lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
			} else {
				pos := (vg - srgbSeg2End) * srgbSeg3Scale
				idx := int(pos)
				lo := srgbTables.seg3[idx]
				lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
			}
			scaled := lut * scale
			q := int64(scaled + 0.5)
			diff := scaled - float64(q)
			if diff < safe && diff > -safe {
				qg = uint16(q)
			} else {
				qg = uint16(srgbTransferQuantSlow(vg, scale))
			}
		}
		vb := b[i]
		var qb uint16
		if !(vb > 0) {
			qb = 0
		} else if vb >= 1 {
			qb = 65535
		} else if vb <= srgbLinearCut {
			qb = uint16(12.92*vb*scale + 0.5)
		} else {
			var lut float64
			if vb < srgbSeg1End {
				pos := (vb - srgbLinearCut) * srgbSeg1Scale
				idx := int(pos)
				lo := srgbTables.seg1[idx]
				lut = lo + (srgbTables.seg1[idx+1]-lo)*(pos-float64(idx))
			} else if vb < srgbSeg2End {
				pos := (vb - srgbSeg1End) * srgbSeg2Scale
				idx := int(pos)
				lo := srgbTables.seg2[idx]
				lut = lo + (srgbTables.seg2[idx+1]-lo)*(pos-float64(idx))
			} else {
				pos := (vb - srgbSeg2End) * srgbSeg3Scale
				idx := int(pos)
				lo := srgbTables.seg3[idx]
				lut = lo + (srgbTables.seg3[idx+1]-lo)*(pos-float64(idx))
			}
			scaled := lut * scale
			q := int64(scaled + 0.5)
			diff := scaled - float64(q)
			if diff < safe && diff > -safe {
				qb = uint16(q)
			} else {
				qb = uint16(srgbTransferQuantSlow(vb, scale))
			}
		}
		binary.BigEndian.PutUint16(dst[off:], qr)
		binary.BigEndian.PutUint16(dst[off+2:], qg)
		binary.BigEndian.PutUint16(dst[off+4:], qb)
		dst[off+6], dst[off+7] = 0xff, 0xff
	}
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

// iccCurveEqual 判断两条ICC输入曲线参数与采样表是否完全相同以共享只读查找表
// 入参: a 曲线A, b 曲线B
// 返回: bool 是否等价
func iccCurveEqual(a, b iccCurve) bool {
	if a.kind != b.kind || a.param != b.param || len(a.table) != len(b.table) {
		return false
	}
	for i := range a.table {
		if a.table[i] != b.table[i] {
			return false
		}
	}
	return true
}

// Image 将原始分量转换为标准图像，输出原点为零，不修改原图
// 显示通道最高支持16位精度，更高精度须通过Component读取原始样本
// 入参: ctx 上下文
// 返回: image.Image 图像副本, error 错误信息
func (r *Raster) Image(ctx context.Context) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("nil raster")
	}
	if err := validateInfo(r.info); err != nil {
		return nil, err
	}
	info := r.info
	info.Bounds = r.extent
	plan, err := makeDisplayPlan(ctx, info)
	if err != nil {
		return nil, err
	}
	plan.grid = displayGrid(r.info.Bounds, plan.step)
	return renderRasterImage(ctx, r, plan)
}

// checkSize 检查输出尺寸及像素缓冲大小不发生整型溢出
// 返回: error 错误信息
func (p displayPlan) checkSize() error {
	maxInt := uint64(^uint(0) >> 1)
	pixels, err := checkedMul(uint64(p.grid.Dx()), uint64(p.grid.Dy()), maxInt)
	if err != nil {
		return err
	}
	_, err = checkedMul(pixels, uint64(p.bytesPerPixel), maxInt)
	return err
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

// decodeSupportingTiles 解码目标区域及显示所需相邻样本所在的瓦片，多独立瓦片自动启用并行
// 入参: ctx 上下文, result 目标图像, reduce 分辨率缩减级数, skip 已重建瓦片索引，负值表示不跳过, pool 持久化工作池
// 返回: error 错误信息
func (d *Decoder) decodeSupportingTiles(ctx context.Context, result *Raster, reduce int, skip int, pool *waveletPool) error {
	area := d.index.tileRange(result.supportBounds(), reduce)
	if skip < 0 {
		if err := d.prepareTileCache(ctx, result, reduce); err != nil {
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
			if index == skip || !result.needsTile(reduceBounds(d.index.tileBounds(index), reduce)) {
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
	if len(tiles) >= 2 && (!d.hasTileCache() || fullImage) && workers >= 2 {
		tileWorkers := min(workers, len(tiles))
		return d.decodeTilesParallel(ctx, tiles, result, reduce, tileWorkers, max(1, workers/tileWorkers))
	}
	for _, index := range tiles {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := d.decodeCachedTile(ctx, index, result, reduce, pool); err != nil {
			return fmt.Errorf("tile %d: %w", index, err)
		}
	}
	return nil
}

// decodeTilesParallel 并发解码互不重叠瓦片并写入原始分量缓冲
// 入参: ctx 上下文, tiles 待解码瓦片索引列表, result 目标图像, reduce 分辨率缩减级数, tileWorkers 瓦片级并发数, innerWorkers 单瓦片内并发上限
// 返回: error 错误信息
func (d *Decoder) decodeTilesParallel(ctx context.Context, tiles []int, result *Raster, reduce int, tileWorkers, innerWorkers int) error {
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	count := len(tiles)
	var next atomic.Int64
	var mu sync.Mutex
	var firstErr error
	var panicValue any
	var panicked bool
	pools := d.borrowTilePools(tileWorkers, innerWorkers)
	defer d.returnTilePools(pools)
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
			if prepared := d.cachedTile(index, reduce); prepared != nil {
				err = d.reconstructTileWorkersReduce(child, prepared, result, reduce, innerWorkers, localPool)
			} else {
				err = d.decodeTileWorkersReduce(child, index, result, reduce, innerWorkers, localPool)
			}
			if err == nil {
				continue
			}
			mu.Lock()
			if firstErr == nil {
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
	return firstErr
}

// decodeDirectDisplay 跳过中间整图Raster分配，将各瓦片解码结果直接融合写入标准图像
// 入参: ctx 上下文, plan 显示参数
// 返回: image.Image 标准图像, error 错误信息
func (d *Decoder) decodeDirectDisplay(ctx context.Context, plan displayPlan) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.closed || d.decoderMeta == nil {
		return nil, fmt.Errorf("decoder is closed")
	}
	d.clearTileCache()
	pixels := uint64(plan.grid.Dx()) * uint64(plan.grid.Dy())
	if plan.icc != nil && pixels >= 256 {
		if err := plan.icc.prepare(ctx, d.info, plan.colors, pixels); err != nil {
			return nil, err
		}
	}
	m, pix := displayImage(plan)
	subsampled := plan.space == ColorSYCC && len(d.info.Components) >= 3 && (d.info.Components[1].XStep > 1 || d.info.Components[1].YStep > 1)
	target := &directDisplayTarget{
		pix:        pix,
		grid:       plan.grid,
		stride:     plan.grid.Dx() * plan.bytesPerPixel,
		plan:       plan,
		subsampled: subsampled,
	}
	if plan.wide && plan.icc == nil {
		for i := range plan.count {
			if plan.precisions[i] != 12 && plan.precisions[i] != 16 {
				target.scaleLUTs[i] = makeScale16LUT(plan.precisions[i])
			}
		}
	}
	if plan.wide && plan.alpha >= 0 && plan.alphaPrec != 12 && plan.alphaPrec != 16 {
		target.scaleLUTs[3] = makeScale16LUT(plan.alphaPrec)
	}
	reduce := d.options.Reduce
	area := d.index.tileRange(plan.grid, reduce)
	var tiles []int
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			index := y*d.index.columns + x
			if !reduceBounds(d.index.tileBounds(index), reduce).Overlaps(plan.grid) {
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
		if err := d.decodeTilesDirectParallel(ctx, tiles, target, tileWorkers, max(1, workers/tileWorkers)); err != nil {
			return nil, err
		}
		return m, nil
	}
	pool := d.borrowWaveletPool(d.options.Workers)
	defer d.returnWaveletPool(pool)
	for _, index := range tiles {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := d.decodeTileDirectWorkers(ctx, index, target, d.options.Workers, pool); err != nil {
			return nil, fmt.Errorf("tile %d: %w", index, err)
		}
	}
	return m, nil
}

// decodeTilesDirectParallel 并发解码互不重叠瓦片并直接融合写入标准图像
// 入参: ctx 上下文, tiles 瓦片索引列表, target 直写图像目标, tileWorkers 瓦片并发数, innerWorkers 单瓦片内并发上限
// 返回: error 错误信息
func (d *Decoder) decodeTilesDirectParallel(ctx context.Context, tiles []int, target *directDisplayTarget, tileWorkers, innerWorkers int) error {
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	count := len(tiles)
	var next atomic.Int64
	var mu sync.Mutex
	var firstErr error
	var panicValue any
	var panicked bool
	pools := d.borrowTilePools(tileWorkers, innerWorkers)
	defer d.returnTilePools(pools)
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
			err := d.decodeTileDirectWorkers(child, index, target, innerWorkers, localPool)
			if err == nil {
				continue
			}
			mu.Lock()
			if firstErr == nil {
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
	return firstErr
}

// decodeTileDirectWorkers 按指定并发上限和工作池解码单个瓦片并直接融合写入标准图像
// 入参: ctx 上下文, tile 瓦片索引, target 直写图像目标, workers 瓦片内并发上限, pool 可复用工作池
// 返回: error 错误信息
func (d *Decoder) decodeTileDirectWorkers(ctx context.Context, tile int, target *directDisplayTarget, workers int, pool *waveletPool) error {
	prepared, err := d.prepareTile(ctx, tile, target.grid)
	if err != nil {
		return err
	}
	return d.reconstructTileDirectWorkers(ctx, prepared, target, workers, pool)
}

// reconstructDirectSYCCSubsampled 重建4:2:0或4:2:2 8位sYCC瓦片并直接融合写入标准RGBA/NRGBA图像
// 入参: ctx 上下文, tile 瓦片解码状态, target 直写图像目标, workers 瓦片内并发上限, pool 可复用工作池
// 返回: error 错误信息
func (d *Decoder) reconstructDirectSYCCSubsampled(ctx context.Context, tile *tileDecoding, target *directDisplayTarget, workers int, pool *waveletPool) error {
	params, layouts := tile.params, tile.layouts
	if params.defaults.mct {
		return FormatError("component transform dimensions")
	}
	var cbData, crData []byte
	var cbBounds, crBounds image.Rectangle
	var windows [2]image.Rectangle
	var precisions [2]uint8
	for k := range 2 {
		windows[k] = componentBounds(target.grid, d.info.Components[1+k])
		precisions[k] = 8
	}
	chromaBatch := d.prepareTileBatchLayouts(tile, 1, 1, 2, windows[:], precisions[:])
	samples, count, err := d.reconstructTileBatch(ctx, tile, 1, 2, precisions[:], &chromaBatch, workers, pool)
	if err != nil {
		return err
	}
	for k := range count {
		s := samples[k]
		b := s.bounds
		size := b.Dx() * b.Dy()
		buf := make([]byte, size)
		w := b.Dx()
		for dy := range b.Dy() {
			sampleToU8Chunk(buf[dy*w:(dy+1)*w], s, dy*w, w)
		}
		if k == 0 {
			cbData, cbBounds = buf, b
		} else {
			crData, crBounds = buf, b
		}
		s.release()
	}
	yWin := componentBounds(target.grid, d.info.Components[0])
	yShift := uint(d.info.Components[1].YStep - 1)
	if len(layouts) == 3 {
		yWins := [1]image.Rectangle{yWin}
		yPrecs := [1]uint8{8}
		batch := d.prepareTileBatchLayouts(tile, 0, 1, 1, yWins[:], yPrecs[:])
		ySamples, _, err := d.reconstructTileBatch(ctx, tile, 1, 1, yPrecs[:], &batch, workers, pool)
		if err != nil {
			return err
		}
		defer ySamples[0].release()
		return storeDirectSYCCSubsampled(ctx, pool, target, ySamples[0], false, tileSamples{}, cbData, cbBounds, crData, crBounds, yShift, workers)
	}
	yWins := [1]image.Rectangle{yWin}
	yPrecs := [1]uint8{8}
	yBatch := d.prepareTileBatchLayouts(tile, 0, 1, 1, yWins[:], yPrecs[:])
	ySamples, _, err := d.reconstructTileBatch(ctx, tile, 1, 1, yPrecs[:], &yBatch, workers, pool)
	if err != nil {
		return err
	}
	err = storeDirectSYCCSubsampled(ctx, pool, target, ySamples[0], false, tileSamples{}, cbData, cbBounds, crData, crBounds, yShift, workers)
	ySamples[0].release()
	if err != nil {
		return err
	}
	aWin := [1]image.Rectangle{componentBounds(target.grid, d.info.Components[3])}
	aBatch := d.prepareTileBatchLayouts(tile, 3, 1, 1, aWin[:], yPrecs[:])
	aSamples, _, err := d.reconstructTileBatch(ctx, tile, 1, 1, yPrecs[:], &aBatch, workers, pool)
	if err != nil {
		return err
	}
	defer aSamples[0].release()
	return storeDirectChannel(ctx, pool, target, aSamples[0], 3, false, workers)
}

// reconstructTileDirectWorkers 合并同瓦片多分量并发重建并单趟融合直出标准图像像素缓冲，消除中间Raster与全图色彩回写
// 入参: ctx 上下文, tile 瓦片解码状态, target 直写图像目标, workers 瓦片内并发上限, pool 可复用工作池
// 返回: error 错误信息
func (d *Decoder) reconstructTileDirectWorkers(ctx context.Context, tile *tileDecoding, target *directDisplayTarget, workers int, pool *waveletPool) error {
	if target.subsampled {
		return d.reconstructDirectSYCCSubsampled(ctx, tile, target, workers, pool)
	}
	params, layouts := tile.params, tile.layouts
	isWide := target.plan.wide
	isICC := target.plan.icc != nil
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
			precisions[c] = d.info.Components[c].Precision
		}
		firstBatch = d.prepareTileBatchLayouts(tile, 0, minCount, n, windows[:n], precisions[:n])
		hasFirstBatch = true
		if (!isWide || isICC) && canUseRollingComponents(firstBatch.compLayouts[:n], firstBatch.areas[:n], firstBatch.useCompact[:n], workers) {
			return reconstructRollingToDirect(ctx, d.source, firstBatch.compLayouts[:n], firstBatch.quants[:n], precisions[:n], target, params.defaults.mct, firstBatch.useCompact[0], workers, pool)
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
			precisions[c] = d.info.Components[first+c].Precision
		}
		var batch tileBatchLayouts
		if first == 0 && hasFirstBatch {
			batch = firstBatch
		} else {
			batch = d.prepareTileBatchLayouts(tile, first, minCount, maxCount, windows[:maxCount], precisions[:maxCount])
		}
		samples, count, err := d.reconstructTileBatch(ctx, tile, minCount, maxCount, precisions[:maxCount], &batch, workers, pool)
		if err != nil {
			return err
		}
		releaseSamples := func() {
			for c := range count {
				samples[c].release()
			}
		}
		if isICC {
			if target.plan.count == 1 {
				if first == 0 && count == 2 {
					err = storeDirectICCGray(ctx, pool, target, samples[0], true, samples[1], workers)
				} else if first == 0 {
					err = storeDirectICCGray(ctx, pool, target, samples[0], false, tileSamples{}, workers)
				} else if isWide {
					err = storeDirectChannel16(ctx, pool, target, samples[0], 3, false, workers)
				} else {
					err = storeDirectAlphaOnly8(ctx, pool, target, samples[0], workers)
				}
			} else if first == 0 && count >= 3 {
				err = storeDirectICCRGB(ctx, pool, target, samples[:count], count == 4, params.defaults.mct, params.styles[0].reversible, workers)
			} else if isWide {
				err = storeDirectChannel16(ctx, pool, target, samples[0], 3, false, workers)
			} else {
				err = storeDirectAlphaOnly8(ctx, pool, target, samples[0], workers)
			}
			releaseSamples()
			if err != nil {
				return err
			}
			first += count
			continue
		}
		if isWide {
			switch target.plan.space {
			case ColorGray:
				if target.plan.alpha < 0 {
					err = storeDirectGray16(ctx, pool, target, samples[0], workers)
				} else if first == 0 && count == 2 {
					err = storeDirectGrayAlpha16(ctx, pool, target, samples[0], samples[1], workers)
				} else if first == 0 {
					err = storeDirectGrayAlphaColor16(ctx, pool, target, samples[0], workers)
				} else {
					err = storeDirectChannel16(ctx, pool, target, samples[0], 3, false, workers)
				}
			case ColorSRGB:
				if first == 0 && count >= 3 {
					err = storeDirectRGB16(ctx, pool, target, samples[:count], count == 4, params.defaults.mct, params.styles[0].reversible, workers)
				} else {
					for c := range count {
						if err = storeDirectChannel16(ctx, pool, target, samples[c], first+c, first+c == 2 && target.plan.alpha < 0, workers); err != nil {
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
			continue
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
	if !isWide && !isICC && target.plan.space == ColorSYCC && !syccDone {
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
	if !(x > 0) {
		x = 0
	} else if x > 1 {
		x = 1
	}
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
	if !(value > 0) {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

// convertLinear 将归一化设备值经输入TRC与矩阵转换为线性sRGB强度
// 入参: values 归一化设备值
// 返回: [3]float64 线性sRGB强度
func (t *iccTransform) convertLinear(values [3]float64) [3]float64 {
	for i := range t.count {
		if len(t.input[i]) == 0 {
			values[i] = t.curves[i].value(values[i])
		} else {
			v := values[i]
			if !(v > 0) {
				v = 0
			} else if v > 1 {
				v = 1
			}
			position := v * float64(len(t.input[i])-1)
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

// prepare 为1至12位精度通道预建输入TRC整数查表，等价曲线共享只读表以节省分配与L1缓存
// 入参: ctx 上下文, info 图像信息, channels 颜色通道, pixels 输出像素总数
// 返回: error 错误信息
func (t *iccTransform) prepare(ctx context.Context, info Info, channels [3]int, pixels uint64) error {
	for i := range t.count {
		if err := ctx.Err(); err != nil {
			return err
		}
		precision := channelSpec(info, channels[i]).Precision
		if precision > 12 || len(t.input[i]) != 0 {
			continue
		}
		shared := false
		for j := range i {
			if len(t.input[j]) != 0 && precision == channelSpec(info, channels[j]).Precision && iccCurveEqual(t.curves[i], t.curves[j]) {
				t.input[i] = t.input[j]
				shared = true
				break
			}
		}
		if shared {
			continue
		}
		count := 1 << precision
		if precision > 8 && pixels < uint64(count) {
			continue
		}
		table := make([]float64, count)
		inv := 1.0 / float64(count-1)
		for j := range table {
			table[j] = t.curves[i].value(float64(j) * inv)
		}
		t.input[i] = table
	}
	return ctx.Err()
}
