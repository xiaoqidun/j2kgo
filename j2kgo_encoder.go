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
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"math/bits"
	"slices"
)

// waveletRateWeights 保存各小波子带的失真权重，用于估算重建误差
var waveletRateWeights = makeWaveletRateWeights()

// encodingPlan 保存校验后的网格、变换与输出参数
type encodingPlan struct {
	encodingParameters
	info        Info
	format      Format
	metadata    []MetadataBox
	tileSize    image.Point
	tileOrigin  image.Point
	columns     int
	rows        int
	tiles       map[int]encodingParameters
	tileRates   bool
	headerBytes uint64
	tileCosts   []tileLayerCost
	layerCosts  []uint64
	tlm         bool
	plm         bool
	ppm         bool
	workers     int
	limits      Limits
}

// componentEncoding 保存分量专用的编码及量化参数
type componentEncoding struct {
	coding codingStyle
	quant  quantization
}

// tileLayerCost 保存瓦片每层的数据包数量及整个瓦片的ROI标记开销
type tileLayerCost struct {
	packets uint64
	roi     uint64
}

// ratePoint 保存累计编码遍数、码字长度及系数重建误差
type ratePoint struct {
	passes     int
	rate       int
	distortion float64
}

// EncodeRaster 编码原始分量，保留样本精度、符号及采样间隔
// 入参: ctx 上下文, w 输出流, raster 原始图像, opts 编码选项
// 返回: error 错误信息
func EncodeRaster(ctx context.Context, w io.Writer, raster *Raster, opts *EncodeOptions) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || raster == nil {
		return fmt.Errorf("nil writer or raster")
	}
	plan, err := makeEncodingPlanContext(ctx, raster.info, opts)
	if err != nil {
		return err
	}
	return encodeImage(ctx, w, plan, func(index int, limits Limits) (*Raster, uint64, error) {
		return raster, 0, nil
	})
}

// Encode 编码标准图像，opts为nil时使用无损JP2格式
// 入参: w 输出流, m 图像, opts 编码选项
// 返回: error 错误信息
func Encode(w io.Writer, m image.Image, opts *EncodeOptions) error {
	return EncodeContext(context.Background(), w, m, opts)
}

// EncodeContext 按瓦片编码标准图像，输出图像的原点为零
// 入参: ctx 上下文, w 输出流, m 图像, opts 编码选项
// 返回: error 错误信息
func EncodeContext(ctx context.Context, w io.Writer, m image.Image, opts *EncodeOptions) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || m == nil {
		return fmt.Errorf("nil writer or image")
	}
	info := standardImageInfo(m)
	plan, err := makeEncodingPlanContext(ctx, info, opts)
	if err != nil {
		return err
	}
	return encodeImage(ctx, w, plan, func(index int, limits Limits) (*Raster, uint64, error) {
		raster, err := standardImageTile(ctx, m, info, plan.tileBounds(index), limits)
		if err != nil {
			return nil, 0, err
		}
		memory := rasterMetadataSize(info)
		for _, c := range raster.components {
			memory += uint64(len(c.data))
		}
		return raster, memory, nil
	})
}

// makeEncodingPlanContext 校验编码选项并准备全局和瓦片参数，支持取消操作
// 入参: ctx 上下文, info 原始图像信息, opts 编码选项
// 返回: encodingPlan 编码参数, error 错误信息
func makeEncodingPlanContext(ctx context.Context, info Info, opts *EncodeOptions) (encodingPlan, error) {
	if err := ctx.Err(); err != nil {
		return encodingPlan{}, err
	}
	if err := validateInfo(info); err != nil {
		return encodingPlan{}, err
	}
	if len(info.Components) > 16383 && hasRegistration(info) {
		return encodingPlan{}, FormatError("component registration exceeds marker length")
	}
	var options EncodeOptions
	if opts != nil {
		options = *opts
	}
	if options.Format > FormatJ2K || options.Progression > CPRL || options.ColorTransform > ColorTransformIrreversible || options.Wavelet > Wavelet97 || options.CodeBlockStyle&^63 != 0 || options.TilePartPackets < 0 || options.Workers < 0 || options.PPM && options.PPT {
		return encodingPlan{}, fmt.Errorf("invalid encoding options")
	}
	if options.TileSize == (image.Point{}) {
		options.TileSize = image.Pt(min(1024, info.Bounds.Dx()), min(1024, info.Bounds.Dy()))
	}
	if options.TileSize.X < 1 || options.TileSize.Y < 1 || uint64(options.TileSize.X) > 0xffffffff || uint64(options.TileSize.Y) > 0xffffffff {
		return encodingPlan{}, fmt.Errorf("invalid tile size")
	}
	if options.CodeBlockSize == (image.Point{}) {
		options.CodeBlockSize = image.Pt(64, 64)
	}
	if options.CodeBlockSize.X < 4 || options.CodeBlockSize.Y < 4 || options.CodeBlockSize.X > 1024 || options.CodeBlockSize.Y > 1024 || !powerOfTwo(options.CodeBlockSize.X) || !powerOfTwo(options.CodeBlockSize.Y) || options.CodeBlockSize.X*options.CodeBlockSize.Y > 4096 {
		return encodingPlan{}, fmt.Errorf("invalid code-block size")
	}
	plan := encodingPlan{info: info, format: options.Format, tileSize: options.TileSize, workers: options.Workers, limits: options.Limits.normalized()}
	plan.encodingParameters = encodingParameters{progression: options.Progression, layerCount: 1, sop: options.SOP, eph: options.EPH}
	plan.partPackets = options.TilePartPackets
	plan.tlm = options.TLM
	plan.plm = options.PLM
	plan.plt = options.PLT
	plan.ppt = options.PPT
	plan.ppm = options.PPM
	plan.tileOrigin = info.Bounds.Min
	if options.TileOrigin != nil {
		plan.tileOrigin = *options.TileOrigin
	}
	if plan.tileOrigin.X < 0 || plan.tileOrigin.Y < 0 || plan.tileOrigin.X > info.Bounds.Min.X || plan.tileOrigin.Y > info.Bounds.Min.Y || info.Bounds.Min.X-plan.tileOrigin.X >= plan.tileSize.X || info.Bounds.Min.Y-plan.tileOrigin.Y >= plan.tileSize.Y {
		return encodingPlan{}, fmt.Errorf("invalid tile origin")
	}
	if len(options.Layers) > 65535 {
		return encodingPlan{}, fmt.Errorf("too many quality layers")
	}
	for i, layer := range options.Layers {
		if math.IsNaN(layer.BitsPerPixel) || math.IsInf(layer.BitsPerPixel, 0) || layer.BitsPerPixel < 0 || (layer.BitsPerPixel == 0 && i != len(options.Layers)-1) || (i > 0 && layer.BitsPerPixel != 0 && layer.BitsPerPixel <= options.Layers[i-1].BitsPerPixel) {
			return encodingPlan{}, fmt.Errorf("invalid quality layer rate")
		}
	}
	if len(options.Layers) > 0 {
		memory := uint64(len(options.Layers)) * 8
		if memory >= plan.limits.MaxMemoryBytes {
			return encodingPlan{}, &LimitError{Resource: "quality layer memory", Limit: plan.limits.MaxMemoryBytes, Required: memory + 1}
		}
		plan.layers = append([]Layer(nil), options.Layers...)
		plan.layerCount = len(plan.layers)
		plan.limits.MaxMemoryBytes -= memory
	}
	plan.columns, plan.rows = ceilDiv(info.Bounds.Max.X-plan.tileOrigin.X, plan.tileSize.X), ceilDiv(info.Bounds.Max.Y-plan.tileOrigin.Y, plan.tileSize.Y)
	if _, err := checkedProduct("tile count", uint64(plan.columns), uint64(plan.rows), 65535); err != nil {
		return encodingPlan{}, err
	}
	minimum := min(plan.tileSize.X, plan.tileSize.Y)
	var samples uint64
	for _, c := range info.Components {
		bounds := componentBounds(info.Bounds, c)
		n, err := checkedProduct("samples", uint64(bounds.Dx()), uint64(bounds.Dy()), plan.limits.MaxSamples)
		if err != nil {
			return encodingPlan{}, err
		}
		samples, err = checkTotal("samples", samples, n, plan.limits.MaxSamples)
		if err != nil {
			return encodingPlan{}, err
		}
		minimum = min(minimum, max(1, plan.tileSize.X/int(c.XStep)), max(1, plan.tileSize.Y/int(c.YStep)))
		if len(options.ProgressionChanges) == 0 && (options.Progression == RPCL || options.Progression == PCRL) && (!powerOfTwo(int(c.XStep)) || !powerOfTwo(int(c.YStep))) {
			return encodingPlan{}, fmt.Errorf("progression requires power-of-two sampling")
		}
	}
	levels := min(5, bits.Len(uint(minimum))-1)
	if options.DecompositionLevels != nil {
		levels = *options.DecompositionLevels
	}
	if levels < 0 || levels > 32 {
		return encodingPlan{}, fmt.Errorf("invalid decomposition levels")
	}
	if len(options.PrecinctSizes) != 0 && len(options.PrecinctSizes) != levels+1 {
		return encodingPlan{}, fmt.Errorf("precinct count must match resolution count")
	}
	memory := uint64(levels+1) * 16
	if memory >= plan.limits.MaxMemoryBytes {
		return encodingPlan{}, &LimitError{Resource: "encoding parameter memory", Limit: plan.limits.MaxMemoryBytes, Required: memory + 1}
	}
	plan.limits.MaxMemoryBytes -= memory
	plan.coding = codingStyle{levels: levels, blockSize: options.CodeBlockSize, style: options.CodeBlockStyle, reversible: options.Wavelet == Wavelet53, precincts: make([]image.Point, levels+1)}
	for level := range plan.coding.precincts {
		size := image.Pt(32768, 32768)
		if len(options.PrecinctSizes) != 0 {
			size = options.PrecinctSizes[level]
		}
		if !powerOfTwo(size.X) || !powerOfTwo(size.Y) || size.X > 32768 || size.Y > 32768 || (level > 0 && (size.X < 2 || size.Y < 2)) {
			return encodingPlan{}, fmt.Errorf("invalid precinct size")
		}
		plan.coding.precincts[level] = size
	}
	if err := plan.setComponents(options.Quantization, options.Components); err != nil {
		return encodingPlan{}, err
	}
	if err := plan.setROI(options.ROI); err != nil {
		return encodingPlan{}, err
	}
	if err := plan.setProgressions(options.ProgressionChanges); err != nil {
		return encodingPlan{}, err
	}
	rgb := info.ColorSpace == ColorSRGB
	if len(info.ICCProfile) != 0 {
		rgb = len(info.ICCProfile) >= 20 && string(info.ICCProfile[16:20]) == "RGB "
	}
	plan.mct = rgb && standardMCTChannels(info) && len(info.Components) >= 3 && info.Components[0] == info.Components[1] && info.Components[0] == info.Components[2]
	switch options.ColorTransform {
	case ColorTransformNone:
		plan.mct = false
	case ColorTransformReversible, ColorTransformIrreversible:
		plan.mct = true
		if (options.ColorTransform == ColorTransformReversible) != plan.componentCoding(0).reversible {
			return encodingPlan{}, fmt.Errorf("color and wavelet transforms must use the same reversibility")
		}
	}
	if plan.mct {
		first := plan.componentCoding(0)
		for c := 1; c < 3; c++ {
			style := plan.componentCoding(c)
			if first.reversible != style.reversible {
				if options.ColorTransform != ColorTransformAuto {
					return encodingPlan{}, fmt.Errorf("incompatible component transform coding")
				}
				plan.mct = false
				break
			}
		}
	}
	if plan.mct && (len(info.Components) < 3 || info.Components[0].Precision != info.Components[1].Precision || info.Components[0].Precision != info.Components[2].Precision || info.Components[0].XStep != info.Components[1].XStep || info.Components[0].XStep != info.Components[2].XStep || info.Components[0].YStep != info.Components[1].YStep || info.Components[0].YStep != info.Components[2].YStep) {
		return encodingPlan{}, fmt.Errorf("incompatible component transform")
	}
	if plan.format == FormatJP2 && info.ColorSpace == ColorUnknown && len(info.ICCProfile) == 0 {
		return encodingPlan{}, fmt.Errorf("JP2 encoding requires a color specification")
	}
	if plan.format == FormatJP2 {
		if err := validateColorChannels(info); err != nil {
			return encodingPlan{}, err
		}
		if len(info.ICCProfile) == 0 && info.ColorSpace != ColorSRGB && info.ColorSpace != ColorGray && info.ColorSpace != ColorSYCC {
			return encodingPlan{}, UnsupportedError("JP2 color specification")
		}
		if plan.mct && (!rgb || !standardMCTChannels(info)) {
			return encodingPlan{}, fmt.Errorf("JP2 component transform requires ordered RGB channels")
		}
	}
	if err := plan.setTiles(ctx, options); err != nil {
		return encodingPlan{}, err
	}
	if err := plan.setMetadata(ctx, options.Metadata); err != nil {
		return encodingPlan{}, err
	}
	return plan, nil
}

// standardMCTChannels 检查通道映射是否保持前三个颜色分量的顺序
// 入参: info 图像信息
// 返回: bool 是否保持原分量顺序
func standardMCTChannels(info Info) bool {
	if len(info.Mapping) > 0 {
		if len(info.Mapping) < 3 {
			return false
		}
		for i, mapping := range info.Mapping[:3] {
			if mapping.Type != MappingDirect || int(mapping.Component) != i {
				return false
			}
		}
	}
	for _, channel := range info.Channels {
		if channel.Type == ChannelColor && channel.Association >= 1 && channel.Association <= 3 && channel.Index != channel.Association-1 {
			return false
		}
	}
	return true
}

// encodingQuantization 生成保护位及各子带的量化参数
// 入参: precision 分量精度, coding 编码方式
// 返回: quantization 量化参数
func encodingQuantization(precision uint8, coding codingStyle) quantization {
	q := quantization{guard: max(2, min(7, int(precision)-27)), steps: make([]quantStep, 3*coding.levels+1)}
	if !coding.reversible {
		q.kind = 2
	}
	for i := range q.steps {
		gain := 0
		if i > 0 {
			gain = 1
			if i%3 == 0 {
				gain = 2
			}
		}
		q.steps[i].exponent = min(31, int(precision)+gain)
	}
	return q
}

// isExact8BitChannel 判断16位通道值是否可由8位整数无损表示
// 入参: v 16位通道值
// 返回: bool 是否为8位精确值
func isExact8BitChannel(v uint32) bool {
	return v == (v>>8)*0x101
}

// palettedImageFormat 分析调色板精度与透明度，确定最小无损通道规格
// 入参: palette 调色板
// 返回: uint8 样本位深, int 通道数, ChannelType 透明通道类型
func palettedImageFormat(palette color.Palette) (uint8, int, ChannelType) {
	hasAlpha := false
	wide := false
	nonPremul := true
	for _, c := range palette {
		if c == nil {
			hasAlpha = true
			continue
		}
		switch v := c.(type) {
		case color.NRGBA:
			if v.A != 255 {
				hasAlpha = true
			}
		case color.NYCbCrA:
			if v.A != 255 {
				hasAlpha = true
			}
		case color.RGBA:
			if v.A != 255 {
				hasAlpha = true
				nonPremul = false
			}
		case color.Alpha:
			if v.A != 255 {
				hasAlpha = true
				nonPremul = false
			}
		case color.Gray, color.YCbCr, color.CMYK:
		case color.NRGBA64:
			if v.A != 0xffff {
				hasAlpha = true
			}
			if !isExact8BitChannel(uint32(v.R)) || !isExact8BitChannel(uint32(v.G)) || !isExact8BitChannel(uint32(v.B)) || !isExact8BitChannel(uint32(v.A)) {
				wide = true
			}
		default:
			r, g, b, a := c.RGBA()
			if a != 0xffff {
				hasAlpha = true
				nonPremul = false
			}
			if !isExact8BitChannel(r) || !isExact8BitChannel(g) || !isExact8BitChannel(b) || !isExact8BitChannel(a) {
				wide = true
			}
		}
	}
	precision := uint8(8)
	if wide {
		precision = 16
	}
	if !hasAlpha {
		return precision, 3, ChannelPremultiplied
	}
	if nonPremul {
		return precision, 4, ChannelOpacity
	}
	return precision, 4, ChannelPremultiplied
}

// paletteSampleTable 按目标编码规格预转换调色板颜色为样本查找表
// 入参: palette 调色板, info 编码信息
// 返回: [][4]int64 调色板样本表
func paletteSampleTable(palette color.Palette, info Info) [][4]int64 {
	wide := info.Components[0].Precision == 16
	opacity := len(info.Channels) == 4 && info.Channels[3].Type == ChannelOpacity
	table := make([][4]int64, len(palette))
	for i, c := range palette {
		if c == nil {
			continue
		}
		if opacity {
			if wide {
				v := color.NRGBA64Model.Convert(c).(color.NRGBA64)
				table[i] = [4]int64{int64(v.R), int64(v.G), int64(v.B), int64(v.A)}
				continue
			}
			v := color.NRGBAModel.Convert(c).(color.NRGBA)
			table[i] = [4]int64{int64(v.R), int64(v.G), int64(v.B), int64(v.A)}
			continue
		}
		r, g, b, a := c.RGBA()
		if wide {
			table[i] = [4]int64{int64(r), int64(g), int64(b), int64(a)}
		} else {
			table[i] = [4]int64{int64(r >> 8), int64(g >> 8), int64(b >> 8), int64(a >> 8)}
		}
	}
	return table
}

// standardImageInfo 根据标准图像类型确定分量精度及透明度类型
// 入参: m 图像
// 返回: Info 编码信息
func standardImageInfo(m image.Image) Info {
	info := Info{Bounds: image.Rect(0, 0, m.Bounds().Dx(), m.Bounds().Dy()), ColorSpace: ColorSRGB}
	precision, count, alpha := uint8(16), 4, ChannelPremultiplied
	switch v := m.(type) {
	case *image.Gray:
		precision, count, info.ColorSpace = 8, 1, ColorGray
	case *image.Gray16:
		count, info.ColorSpace = 1, ColorGray
	case *image.NRGBA:
		precision, alpha = 8, ChannelOpacity
	case *image.NRGBA64:
		alpha = ChannelOpacity
	case *image.RGBA:
		precision = 8
	case *image.RGBA64:
	case *image.YCbCr, *image.CMYK:
		precision, count = 8, 3
	case *image.NYCbCrA:
		precision, alpha = 8, ChannelOpacity
	case *image.Paletted:
		precision, count, alpha = palettedImageFormat(v.Palette)
	case *image.Alpha:
		precision = 8
	}
	info.Components = make([]ComponentInfo, count)
	for c := range info.Components {
		info.Components[c] = ComponentInfo{Precision: precision, XStep: 1, YStep: 1}
	}
	if count == 4 {
		info.Channels = []ChannelInfo{{Index: 0, Type: ChannelColor, Association: 1}, {Index: 1, Type: ChannelColor, Association: 2}, {Index: 2, Type: ChannelColor, Association: 3}, {Index: 3, Type: alpha}}
	}
	return info
}

// standardImageTile 按分量精度提取单个瓦片的样本，对RGBA/YCbCr/CMYK等标准图像直读源平面与SIMD单趟解交错
// 入参: ctx 上下文, m 图像, info 图像信息, bounds 瓦片边界, limits 资源限制
// 返回: *Raster 瓦片样本, error 错误信息
func standardImageTile(ctx context.Context, m image.Image, info Info, bounds image.Rectangle, limits Limits) (*Raster, error) {
	info.Bounds = bounds
	raster, err := newRasterContext(ctx, info, limits)
	if err != nil {
		return nil, err
	}
	origin := m.Bounds().Min
	_, native := m.(image.RGBA64Image)
	var pal *image.Paletted
	var palTable [][4]int64
	if p, ok := m.(*image.Paletted); ok {
		pal = p
		palTable = paletteSampleTable(p.Palette, info)
	}
	var pixels []byte
	var stride, sampleWidth int
	var alphaBroadcast bool
	var cmykSrc *image.CMYK
	var ycbcrSrc *image.YCbCr
	var nycbcraSrc *image.NYCbCrA
	if bounds.Add(origin).In(m.Bounds()) {
		switch source := m.(type) {
		case *image.Gray:
			pixels, stride, sampleWidth = source.Pix, source.Stride, 1
		case *image.Gray16:
			pixels, stride, sampleWidth = source.Pix, source.Stride, 2
		case *image.RGBA:
			pixels, stride, sampleWidth = source.Pix, source.Stride, 1
		case *image.NRGBA:
			pixels, stride, sampleWidth = source.Pix, source.Stride, 1
		case *image.RGBA64:
			pixels, stride, sampleWidth = source.Pix, source.Stride, 2
		case *image.NRGBA64:
			pixels, stride, sampleWidth = source.Pix, source.Stride, 2
		case *image.Alpha:
			pixels, stride, sampleWidth, alphaBroadcast = source.Pix, source.Stride, 1, true
		case *image.Alpha16:
			pixels, stride, sampleWidth, alphaBroadcast = source.Pix, source.Stride, 2, true
		case *image.CMYK:
			cmykSrc = source
		case *image.YCbCr:
			ycbcrSrc = source
		case *image.NYCbCrA:
			nycbcraSrc = source
		}
	}
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for left := bounds.Min.X; left < bounds.Max.X; {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			right := left + min(4096, bounds.Max.X-left)
			width := right - left
			if pixels != nil {
				channels := len(raster.components)
				srcChannels := channels
				if alphaBroadcast {
					srcChannels = 1
				}
				pixelWidth := srcChannels * sampleWidth
				start := y*stride + left*pixelWidth
				src := pixels[start : start+width*pixelWidth]
				if sampleWidth == 1 && srcChannels == 4 && channels == 4 {
					c0, c1, c2, c3 := &raster.components[0], &raster.components[1], &raster.components[2], &raster.components[3]
					o0 := (y-c0.storage.Min.Y)*c0.storage.Dx() + left - c0.storage.Min.X
					o1 := (y-c1.storage.Min.Y)*c1.storage.Dx() + left - c1.storage.Min.X
					o2 := (y-c2.storage.Min.Y)*c2.storage.Dx() + left - c2.storage.Min.X
					o3 := (y-c3.storage.Min.Y)*c3.storage.Dx() + left - c3.storage.Min.X
					simdDeinterleaveRGBA8(c0.data[o0:o0+width], c1.data[o1:o1+width], c2.data[o2:o2+width], c3.data[o3:o3+width], src)
					left = right
					continue
				}
				if sampleWidth == 2 && srcChannels == 4 && channels == 4 {
					c0, c1, c2, c3 := &raster.components[0], &raster.components[1], &raster.components[2], &raster.components[3]
					o0 := ((y-c0.storage.Min.Y)*c0.storage.Dx() + left - c0.storage.Min.X) * 2
					o1 := ((y-c1.storage.Min.Y)*c1.storage.Dx() + left - c1.storage.Min.X) * 2
					o2 := ((y-c2.storage.Min.Y)*c2.storage.Dx() + left - c2.storage.Min.X) * 2
					o3 := ((y-c3.storage.Min.Y)*c3.storage.Dx() + left - c3.storage.Min.X) * 2
					d0, d1, d2, d3 := c0.data[o0:o0+width*2], c1.data[o1:o1+width*2], c2.data[o2:o2+width*2], c3.data[o3:o3+width*2]
					_ = d0[width*2-1]
					_ = d1[width*2-1]
					_ = d2[width*2-1]
					_ = d3[width*2-1]
					_ = src[width*8-1]
					for i, s := 0, 0; i < width*2; i, s = i+2, s+8 {
						d0[i], d0[i+1] = src[s+1], src[s]
						d1[i], d1[i+1] = src[s+3], src[s+2]
						d2[i], d2[i+1] = src[s+5], src[s+4]
						d3[i], d3[i+1] = src[s+7], src[s+6]
					}
					left = right
					continue
				}
				for c := range raster.components {
					component := &raster.components[c]
					dstStart := ((y-component.storage.Min.Y)*component.storage.Dx() + left - component.storage.Min.X) * sampleWidth
					dst := component.data[dstStart : dstStart+width*sampleWidth]
					if sampleWidth == 1 && srcChannels == 1 {
						copy(dst, src)
					} else if sampleWidth == 1 {
						for i := range dst {
							dst[i] = src[i*srcChannels+c]
						}
					} else {
						srcOffset := c * sampleWidth
						if alphaBroadcast {
							srcOffset = 0
						}
						for i, offset := 0, srcOffset; i < len(dst); i, offset = i+2, offset+pixelWidth {
							dst[i], dst[i+1] = src[offset+1], src[offset]
						}
					}
				}
				left = right
				continue
			}
			if cmykSrc != nil {
				c0, c1, c2 := &raster.components[0], &raster.components[1], &raster.components[2]
				o0 := (y-c0.storage.Min.Y)*c0.storage.Dx() + left - c0.storage.Min.X
				o1 := (y-c1.storage.Min.Y)*c1.storage.Dx() + left - c1.storage.Min.X
				o2 := (y-c2.storage.Min.Y)*c2.storage.Dx() + left - c2.storage.Min.X
				rDst, gDst, bDst := c0.data[o0:o0+width], c1.data[o1:o1+width], c2.data[o2:o2+width]
				srcOff := cmykSrc.PixOffset(origin.X+left, origin.Y+y)
				src := cmykSrc.Pix[srcOff : srcOff+width*4]
				_ = rDst[width-1]
				_ = gDst[width-1]
				_ = bDst[width-1]
				_ = src[width*4-1]
				for i, s := 0, 0; i < width; i, s = i+1, s+4 {
					w := 0xffff - uint32(src[s+3])*0x101
					rx := (0xffff - uint32(src[s])*0x101) * w
					gx := (0xffff - uint32(src[s+1])*0x101) * w
					bx := (0xffff - uint32(src[s+2])*0x101) * w
					rDst[i] = byte((rx + 1 + (rx >> 16)) >> 24)
					gDst[i] = byte((gx + 1 + (gx >> 16)) >> 24)
					bDst[i] = byte((bx + 1 + (bx >> 16)) >> 24)
				}
				left = right
				continue
			}
			if ycbcrSrc != nil || nycbcraSrc != nil {
				yc := ycbcrSrc
				if nycbcraSrc != nil {
					yc = &nycbcraSrc.YCbCr
				}
				c0, c1, c2 := &raster.components[0], &raster.components[1], &raster.components[2]
				o0 := (y-c0.storage.Min.Y)*c0.storage.Dx() + left - c0.storage.Min.X
				o1 := (y-c1.storage.Min.Y)*c1.storage.Dx() + left - c1.storage.Min.X
				o2 := (y-c2.storage.Min.Y)*c2.storage.Dx() + left - c2.storage.Min.X
				rDst, gDst, bDst := c0.data[o0:o0+width], c1.data[o1:o1+width], c2.data[o2:o2+width]
				copyYCbCrRowToRGBPlanes(rDst, gDst, bDst, yc, origin.X+left, origin.Y+y, width)
				if nycbcraSrc != nil {
					c3 := &raster.components[3]
					o3 := (y-c3.storage.Min.Y)*c3.storage.Dx() + left - c3.storage.Min.X
					aOff := nycbcraSrc.AOffset(origin.X+left, origin.Y+y)
					copy(c3.data[o3:o3+width], nycbcraSrc.A[aOff:aOff+width])
				}
				left = right
				continue
			}
			if pal != nil {
				for x := left; x < right; x++ {
					var values [4]int64
					if idx := int(pal.ColorIndexAt(origin.X+x, origin.Y+y)); idx < len(palTable) {
						values = palTable[idx]
					}
					for c := range raster.components {
						raster.components[c].setSample(x, y, values[c])
					}
				}
				left = right
				continue
			}
			for x := left; x < right; x++ {
				values := standardPixel(m, origin.X+x, origin.Y+y)
				for c := range raster.components {
					if native {
						raster.components[c].setSample(x, y, values[c])
					} else if err := raster.components[c].SetSample(x, y, values[c]); err != nil {
						return nil, err
					}
				}
			}
			left = right
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return raster, nil
}

// copyYCbCrRowToRGBPlanes 直读YCbCr源平面并按与Go标准库逐位一致的整数公式单趟输出RGB三平面
// 入参: rDst 红通道目标行, gDst 绿通道目标行, bDst 蓝通道目标行, src YCbCr源图像, x0 源起始横坐标, y0 源纵坐标, width 像素宽度
func copyYCbCrRowToRGBPlanes(rDst, gDst, bDst []byte, src *image.YCbCr, x0, y0, width int) {
	if width == 0 {
		return
	}
	_ = rDst[width-1]
	_ = gDst[width-1]
	_ = bDst[width-1]
	yOff := src.YOffset(x0, y0)
	yRow := src.Y[yOff : yOff+width]
	_ = yRow[width-1]
	cOff0 := src.COffset(x0, y0)
	switch src.SubsampleRatio {
	case image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio440:
		cbRow := src.Cb[cOff0 : cOff0+width]
		crRow := src.Cr[cOff0 : cOff0+width]
		_ = cbRow[width-1]
		_ = crRow[width-1]
		for i := range width {
			yy1 := int32(yRow[i]) * 0x10101
			cb1 := int32(cbRow[i]) - 128
			cr1 := int32(crRow[i]) - 128
			r := yy1 + 91881*cr1
			if uint32(r)&0xff000000 == 0 {
				r >>= 16
			} else {
				r = ^(r >> 31)
			}
			g := yy1 - 22554*cb1 - 46802*cr1
			if uint32(g)&0xff000000 == 0 {
				g >>= 16
			} else {
				g = ^(g >> 31)
			}
			b := yy1 + 116130*cb1
			if uint32(b)&0xff000000 == 0 {
				b >>= 16
			} else {
				b = ^(b >> 31)
			}
			rDst[i] = byte(r)
			gDst[i] = byte(g)
			bDst[i] = byte(b)
		}
		return
	case image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420:
		if x0 >= 0 {
			i := 0
			ci := cOff0
			if x0&1 != 0 {
				yy1 := int32(yRow[0]) * 0x10101
				cb1 := int32(src.Cb[ci]) - 128
				cr1 := int32(src.Cr[ci]) - 128
				r := yy1 + 91881*cr1
				if uint32(r)&0xff000000 == 0 {
					r >>= 16
				} else {
					r = ^(r >> 31)
				}
				g := yy1 - 22554*cb1 - 46802*cr1
				if uint32(g)&0xff000000 == 0 {
					g >>= 16
				} else {
					g = ^(g >> 31)
				}
				b := yy1 + 116130*cb1
				if uint32(b)&0xff000000 == 0 {
					b >>= 16
				} else {
					b = ^(b >> 31)
				}
				rDst[0], gDst[0], bDst[0] = byte(r), byte(g), byte(b)
				i = 1
				ci++
			}
			for ; i+1 < width; i, ci = i+2, ci+1 {
				cb1 := int32(src.Cb[ci]) - 128
				cr1 := int32(src.Cr[ci]) - 128
				crR := 91881 * cr1
				cg := -22554*cb1 - 46802*cr1
				cbB := 116130 * cb1
				yA := int32(yRow[i]) * 0x10101
				rA := yA + crR
				if uint32(rA)&0xff000000 == 0 {
					rA >>= 16
				} else {
					rA = ^(rA >> 31)
				}
				gA := yA + cg
				if uint32(gA)&0xff000000 == 0 {
					gA >>= 16
				} else {
					gA = ^(gA >> 31)
				}
				bA := yA + cbB
				if uint32(bA)&0xff000000 == 0 {
					bA >>= 16
				} else {
					bA = ^(bA >> 31)
				}
				rDst[i], gDst[i], bDst[i] = byte(rA), byte(gA), byte(bA)
				yB := int32(yRow[i+1]) * 0x10101
				rB := yB + crR
				if uint32(rB)&0xff000000 == 0 {
					rB >>= 16
				} else {
					rB = ^(rB >> 31)
				}
				gB := yB + cg
				if uint32(gB)&0xff000000 == 0 {
					gB >>= 16
				} else {
					gB = ^(gB >> 31)
				}
				bB := yB + cbB
				if uint32(bB)&0xff000000 == 0 {
					bB >>= 16
				} else {
					bB = ^(bB >> 31)
				}
				rDst[i+1], gDst[i+1], bDst[i+1] = byte(rB), byte(gB), byte(bB)
			}
			if i < width {
				yy1 := int32(yRow[i]) * 0x10101
				cb1 := int32(src.Cb[ci]) - 128
				cr1 := int32(src.Cr[ci]) - 128
				r := yy1 + 91881*cr1
				if uint32(r)&0xff000000 == 0 {
					r >>= 16
				} else {
					r = ^(r >> 31)
				}
				g := yy1 - 22554*cb1 - 46802*cr1
				if uint32(g)&0xff000000 == 0 {
					g >>= 16
				} else {
					g = ^(g >> 31)
				}
				b := yy1 + 116130*cb1
				if uint32(b)&0xff000000 == 0 {
					b >>= 16
				} else {
					b = ^(b >> 31)
				}
				rDst[i], gDst[i], bDst[i] = byte(r), byte(g), byte(b)
			}
			return
		}
	}
	for i := range width {
		ci := src.COffset(x0+i, y0)
		yy1 := int32(yRow[i]) * 0x10101
		cb1 := int32(src.Cb[ci]) - 128
		cr1 := int32(src.Cr[ci]) - 128
		r := yy1 + 91881*cr1
		if uint32(r)&0xff000000 == 0 {
			r >>= 16
		} else {
			r = ^(r >> 31)
		}
		g := yy1 - 22554*cb1 - 46802*cr1
		if uint32(g)&0xff000000 == 0 {
			g >>= 16
		} else {
			g = ^(g >> 31)
		}
		b := yy1 + 116130*cb1
		if uint32(b)&0xff000000 == 0 {
			b >>= 16
		} else {
			b = ^(b >> 31)
		}
		rDst[i], gDst[i], bDst[i] = byte(r), byte(g), byte(b)
	}
}

// standardPixel 读取像素通道值，保留标准图像的精度和预乘状态
// 其他图像优先通过RGBA64At读取16位预乘颜色，否则使用Color.RGBA
// 入参: m 图像, x 横坐标, y 纵坐标
// 返回: [4]int64 通道样本
func standardPixel(m image.Image, x, y int) [4]int64 {
	switch m := m.(type) {
	case *image.Gray:
		return [4]int64{int64(m.GrayAt(x, y).Y)}
	case *image.Gray16:
		return [4]int64{int64(m.Gray16At(x, y).Y)}
	case *image.NRGBA:
		c := m.NRGBAAt(x, y)
		return [4]int64{int64(c.R), int64(c.G), int64(c.B), int64(c.A)}
	case *image.NRGBA64:
		c := m.NRGBA64At(x, y)
		return [4]int64{int64(c.R), int64(c.G), int64(c.B), int64(c.A)}
	case *image.RGBA:
		c := m.RGBAAt(x, y)
		return [4]int64{int64(c.R), int64(c.G), int64(c.B), int64(c.A)}
	case *image.YCbCr:
		c := m.YCbCrAt(x, y)
		r, g, b := color.YCbCrToRGB(c.Y, c.Cb, c.Cr)
		return [4]int64{int64(r), int64(g), int64(b)}
	case *image.NYCbCrA:
		c := m.NYCbCrAAt(x, y)
		r, g, b := color.YCbCrToRGB(c.Y, c.Cb, c.Cr)
		return [4]int64{int64(r), int64(g), int64(b), int64(c.A)}
	case *image.CMYK:
		c := m.CMYKAt(x, y)
		r, g, b := color.CMYKToRGB(c.C, c.M, c.Y, c.K)
		return [4]int64{int64(r), int64(g), int64(b)}
	case *image.Alpha:
		a := int64(m.AlphaAt(x, y).A)
		return [4]int64{a, a, a, a}
	case image.RGBA64Image:
		c := m.RGBA64At(x, y)
		return [4]int64{int64(c.R), int64(c.G), int64(c.B), int64(c.A)}
	default:
		r, g, b, a := m.At(x, y).RGBA()
		return [4]int64{int64(r), int64(g), int64(b), int64(a)}
	}
}

// overrideCoding 将分量选项应用到默认编码参数
// 入参: base 默认参数, option 分量选项, budget 参数内存预算
// 返回: codingStyle 合并后的参数, error 错误信息
func overrideCoding(base codingStyle, option ComponentOptions, budget *layoutBudget) (codingStyle, error) {
	coding := base
	if option.Wavelet != nil {
		if *option.Wavelet > Wavelet97 {
			return codingStyle{}, fmt.Errorf("invalid wavelet")
		}
		coding.reversible = *option.Wavelet == Wavelet53
	}
	if option.DecompositionLevels != nil {
		coding.levels = *option.DecompositionLevels
	}
	if coding.levels < 0 || coding.levels > 32 {
		return codingStyle{}, fmt.Errorf("invalid decomposition levels")
	}
	if option.CodeBlockSize != (image.Point{}) {
		coding.blockSize = option.CodeBlockSize
	}
	size := coding.blockSize
	if size.X < 4 || size.Y < 4 || size.X > 1024 || size.Y > 1024 || !powerOfTwo(size.X) || !powerOfTwo(size.Y) || size.X*size.Y > 4096 {
		return codingStyle{}, fmt.Errorf("invalid code-block size")
	}
	if option.CodeBlockStyle != nil {
		coding.style = *option.CodeBlockStyle
	}
	if coding.style&^63 != 0 {
		return codingStyle{}, fmt.Errorf("invalid code-block style")
	}
	if len(option.PrecinctSizes) == 0 && coding.levels == base.levels {
		return coding, nil
	}
	if len(option.PrecinctSizes) != 0 && len(option.PrecinctSizes) != coding.levels+1 {
		return codingStyle{}, fmt.Errorf("precinct count must match resolution count")
	}
	if err := budget.add(uint64(coding.levels+1), 16); err != nil {
		return codingStyle{}, err
	}
	coding.precincts = make([]image.Point, coding.levels+1)
	for level := range coding.precincts {
		size := image.Pt(32768, 32768)
		if len(option.PrecinctSizes) != 0 {
			size = option.PrecinctSizes[level]
		}
		if !powerOfTwo(size.X) || !powerOfTwo(size.Y) || size.X > 32768 || size.Y > 32768 || level > 0 && (size.X < 2 || size.Y < 2) {
			return codingStyle{}, fmt.Errorf("invalid precinct size")
		}
		coding.precincts[level] = size
	}
	return coding, nil
}

// makeEncodingQuantization 校验量化选项并复制子带参数
// 入参: options 量化选项, coding 编码参数, budget 参数内存预算
// 返回: quantization 量化参数, error 错误信息
func makeEncodingQuantization(options *Quantization, coding codingStyle, budget *layoutBudget) (quantization, error) {
	if options.Style > QuantizationExpounded || options.GuardBits > 7 || (options.Style == QuantizationNone) != coding.reversible {
		return quantization{}, fmt.Errorf("invalid quantization style or guard bits")
	}
	count := 3*coding.levels + 1
	if options.Style == QuantizationDerived {
		count = 1
	}
	if len(options.Steps) != count {
		return quantization{}, fmt.Errorf("quantization step count does not match coding style")
	}
	if err := budget.add(1, 48+uint64(count)*16); err != nil {
		return quantization{}, err
	}
	q := quantization{kind: uint8(options.Style), guard: int(options.GuardBits), steps: make([]quantStep, count)}
	for i, step := range options.Steps {
		if step.Exponent > 31 || step.Mantissa > 2047 || q.kind == 0 && step.Mantissa != 0 {
			return quantization{}, fmt.Errorf("invalid quantization step")
		}
		q.steps[i] = quantStep{exponent: int(step.Exponent), mantissa: step.Mantissa}
	}
	return q, nil
}

// equalCoding 比较编码方式及各级区域尺寸
// 入参: a 第一组参数, b 第二组参数
// 返回: bool 是否相同
func equalCoding(a, b codingStyle) bool {
	return a.levels == b.levels && a.blockSize == b.blockSize && a.style == b.style && a.reversible == b.reversible && slices.Equal(a.precincts, b.precincts)
}

// equalQuantization 比较量化方式、保护位及子带参数
// 入参: a 第一组参数, b 第二组参数
// 返回: bool 是否相同
func equalQuantization(a, b quantization) bool {
	return a.kind == b.kind && a.guard == b.guard && slices.Equal(a.steps, b.steps)
}

// makeROIMask 将参考网格区域映射到小波系数，包含逆变换依赖的邻域
// 入参: ctx 上下文, layout 分量分区, info 分量信息, regions 优先区域, budget 内存预算
// 返回: []bool 与变换缓冲顺序一致的掩码，nil表示无相交样本, error 错误信息
func makeROIMask(ctx context.Context, layout *componentLayout, info ComponentInfo, regions []image.Rectangle, budget *layoutBudget) ([]bool, error) {
	var mask []bool
	for _, area := range regions {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		region := componentBounds(area, info).Intersect(layout.bounds)
		if region.Empty() {
			continue
		}
		if mask == nil {
			count := uint64(layout.bounds.Dx()) * uint64(layout.bounds.Dy())
			if err := budget.add(count, 1); err != nil {
				return nil, err
			}
			mask = make([]bool, int(count))
		}
		for level := layout.coding.levels; level >= 0; level-- {
			shift := layout.coding.levels - level
			window := region
			first, last := bandLL, bandLL
			if level > 0 {
				window = waveletWindow(region, reduceBounds(layout.bounds, shift), layout.coding.reversible)
				first, last = bandHL, bandHH
			}
			low := reduceBounds(layout.bounds, shift+1)
			for orientation := first; orientation <= last; orientation++ {
				bounds := subbandBounds(layout.bounds, shift, orientation)
				selection := window
				if level > 0 {
					selection = subbandBounds(window, 0, orientation)
				}
				selection = selection.Intersect(bounds)
				xOffset, yOffset := 0, 0
				if orientation&1 != 0 {
					xOffset = low.Dx()
				}
				if orientation&2 != 0 {
					yOffset = low.Dy()
				}
				for y := selection.Min.Y; y < selection.Max.Y; y++ {
					if err := ctx.Err(); err != nil {
						return nil, err
					}
					start := (y-bounds.Min.Y+yOffset)*layout.bounds.Dx() + selection.Min.X - bounds.Min.X + xOffset
					for i := start; i < start+selection.Dx(); i++ {
						mask[i] = true
					}
				}
			}
			region = reduceBounds(window, 1)
		}
	}
	return mask, nil
}

// emptyLayerCost 计算空包和分段头开销，包含长度表及集中包头的预算
// 入参: plan 编码参数, packets 每层数据包数, layers 累计层数
// 返回: uint64 字节数, error 错误信息
func emptyLayerCost(plan encodingPlan, packets uint64, layers int) (uint64, error) {
	count, err := checkedProduct("packet count", packets, uint64(layers), math.MaxUint64)
	if err != nil {
		return 0, err
	}
	parts := uint64(1)
	if plan.partPackets > 0 && count > 0 {
		parts = (count-1)/uint64(plan.partPackets) + 1
	}
	if parts > 255 {
		return 0, &LimitError{Resource: "encoded tile-parts", Limit: 255, Required: parts}
	}
	if plan.plm {
		perPart := count
		if plan.partPackets > 0 {
			perPart = min(perPart, uint64(plan.partPackets))
		}
		if perPart > 255 {
			return 0, &LimitError{Resource: "PLM tile-part bytes", Limit: 255, Required: perPart}
		}
	}
	size := uint64(1)
	if plan.sop {
		size += 6
	}
	if plan.eph {
		size += 2
	}
	length, err := checkedProduct("packet header bytes", count, size, math.MaxUint64)
	if err != nil {
		return 0, err
	}
	if plan.plt || plan.ppt || plan.ppm {
		remaining := count
		for range parts {
			n := remaining
			if plan.partPackets > 0 {
				n = min(n, uint64(plan.partPackets))
			}
			var cost uint64
			if plan.plt {
				cost, err = emptyPacketLengthSize(n)
				if err != nil {
					return 0, err
				}
			}
			if plan.ppt || plan.ppm {
				packed, err := emptyPackedHeaderSize(n, plan.eph)
				if err != nil {
					return 0, err
				}
				header := uint64(1)
				if plan.eph {
					header += 2
				}
				cost += packed - n*header
			}
			if plan.ppm {
				cost += 9
			}
			length, err = checkTotal("layer header bytes", length, cost, math.MaxUint64)
			if err != nil {
				return 0, err
			}
			remaining -= n
		}
	}
	if plan.plm {
		length, err = checkTotal("layer header bytes", length, count+parts*6, math.MaxUint64)
		if err != nil {
			return 0, err
		}
	}
	return checkTotal("layer header bytes", length, parts*14, math.MaxUint64)
}

// fillMQPassRates 根据编码段各遍累计移位数直接计算截断码长，无需二次MQ解码
// 入参: points 当前段各遍截断点切片, shifts 各遍结束时的MQ累计移位数, data 编码段字节数据, byteOffset 前序编码段累计字节数
func fillMQPassRates(points []ratePoint, shifts []int, data []byte, byteOffset int) {
	if len(points) == 0 {
		return
	}
	if len(data) == 0 {
		for k := range points {
			points[k].rate = byteOffset
		}
		return
	}
	pos, ct, consumed := 0, 0, 0
	stepByteIn := func() {
		current, next := byte(255), byte(255)
		if pos < len(data) {
			current = data[pos]
		}
		if pos+1 < len(data) {
			next = data[pos+1]
		}
		if current == 255 {
			if next > 0x8f {
				ct = 8
				return
			}
			pos++
			ct = 7
			return
		}
		pos++
		ct = 8
	}
	stepByteIn()
	ct -= 7
	last := len(points) - 1
	for k := range points {
		var length int
		if k == last {
			length = len(data)
		} else {
			target := shifts[k]
			for consumed < target {
				if pos >= len(data) {
					consumed = target
					break
				}
				if ct == 0 {
					stepByteIn()
				}
				step := min(target-consumed, ct)
				consumed += step
				ct -= step
			}
			length = min(len(data), pos+1)
		}
		if length > 0 && data[length-1] == 255 {
			length--
		}
		points[k].rate = byteOffset + length
	}
}

// fillRawPassRates 根据旁路编码段各遍写入位置填充截断码长
// 入参: points 当前段各遍截断点切片, positions 各遍结束时的字节位置, data 编码段字节数据, byteOffset 前序编码段累计字节数
func fillRawPassRates(points []ratePoint, positions []int, data []byte, byteOffset int) {
	last := len(points) - 1
	for k := range points {
		length := min(len(data), positions[k])
		if k == last {
			length = len(data)
		}
		if length > 0 && data[length-1] == 255 {
			length--
		}
		points[k].rate = byteOffset + length
	}
}

// rateHull 原地筛选有效截断点，构造码长递增、失真递减的下凸包
// 入参: points 按编码遍排列的截断点
// 返回: []ratePoint 有效截断点
func rateHull(points []ratePoint) []ratePoint {
	hull := points[:0]
	for _, point := range points {
		if len(hull) > 0 && point.distortion >= hull[len(hull)-1].distortion {
			continue
		}
		for len(hull) > 0 && point.rate == hull[len(hull)-1].rate {
			hull = hull[:len(hull)-1]
		}
		for len(hull) > 1 {
			a, b := hull[len(hull)-2], hull[len(hull)-1]
			if (a.distortion-b.distortion)*float64(point.rate-b.rate) > (b.distortion-point.distortion)*float64(b.rate-a.rate) {
				break
			}
			hull = hull[:len(hull)-1]
		}
		hull = append(hull, point)
	}
	return hull
}

// makeWaveletRateWeights 通过合成滤波器的自相关计算子带权重，不计边界效应和系数间的相关性
// 返回: [2][33][4]float64 按小波、合成级数和子带方向排列的失真权重
func makeWaveletRateWeights() [2][33][4]float64 {
	var result [2][33][4]float64
	for wavelet := range result {
		var correlation [2][9]float64
		for band := range correlation {
			var values [32]float64
			values[16+band] = 1
			if wavelet == int(Wavelet53) {
				lift97PairInto(values[:], values[:], 0, -0.25, 0.5)
			} else {
				wavelet97Inverse(values[:], 0)
			}
			for lag := range correlation[band] {
				for i := lag; i < len(values); i++ {
					correlation[band][lag] += values[i] * values[i-lag]
				}
			}
		}
		var previous [17]float64
		previous[8] = 1
		result[wavelet][0][0] = 1
		for level := 1; level <= 32; level++ {
			var current [17]float64
			var high float64
			for k := -8; k <= 8; k++ {
				for lag := -8; lag <= 8; lag++ {
					index := 2*k - lag
					if index >= -8 && index <= 8 {
						current[k+8] += correlation[0][max(lag, -lag)] * previous[index+8]
					}
				}
				high += correlation[1][max(k, -k)] * previous[k+8]
			}
			low := current[8]
			result[wavelet][level] = [4]float64{low * low, high * low, low * high, high * high}
			previous = current
		}
	}
	return result
}

// tileBounds 返回编码瓦片的参考网格边界
// 入参: index 瓦片序号
// 返回: image.Rectangle 瓦片边界
func (p encodingPlan) tileBounds(index int) image.Rectangle {
	x, y := int64(index%p.columns), int64(index/p.columns)
	x0, y0 := int64(p.tileOrigin.X)+x*int64(p.tileSize.X), int64(p.tileOrigin.Y)+y*int64(p.tileSize.Y)
	return image.Rect(int(max(int64(p.info.Bounds.Min.X), x0)), int(max(int64(p.info.Bounds.Min.Y), y0)), int(min(int64(p.info.Bounds.Max.X), x0+int64(p.tileSize.X))), int(min(int64(p.info.Bounds.Max.Y), y0+int64(p.tileSize.Y))))
}

// componentCoding 返回分量专用编码参数，未指定时使用默认参数
// 入参: index 分量索引
// 返回: codingStyle 编码参数
func (p encodingPlan) componentCoding(index int) codingStyle {
	if component, ok := p.components[index]; ok {
		return component.coding
	}
	return p.coding
}

// componentQuantization 优先使用分量专用量化参数，其次使用默认参数，均未指定时自动生成
// 入参: index 分量索引
// 返回: quantization 量化参数
func (p encodingPlan) componentQuantization(index int) quantization {
	if component, ok := p.components[index]; ok {
		return component.quant
	}
	if p.quant != nil {
		return *p.quant
	}
	return encodingQuantization(p.info.Components[index].Precision, p.coding)
}

// maxLevels 返回所有分量的最大分解级数
// 返回: int 分解级数
func (p encodingPlan) maxLevels() int {
	if len(p.components) == 0 {
		return p.coding.levels
	}
	levels := 0
	for c := range p.info.Components {
		levels = max(levels, p.componentCoding(c).levels)
	}
	return levels
}

// setComponents 校验并复制默认量化参数和分量专用参数
// 入参: quant 默认量化参数, options 分量选项
// 返回: error 错误信息
func (p *encodingPlan) setComponents(quant *Quantization, options []ComponentOptions) error {
	budget := layoutBudget{limit: p.limits.MaxMemoryBytes}
	if len(options) > len(p.info.Components) {
		return fmt.Errorf("too many component options")
	}
	if quant != nil {
		q, err := makeEncodingQuantization(quant, p.coding, &budget)
		if err != nil {
			return err
		}
		p.quant = &q
	}
	if len(options) > 0 {
		if err := budget.add(uint64(len(options)), 256); err != nil {
			return err
		}
		p.components = make(map[int]componentEncoding, len(options))
	}
	for _, option := range options {
		if option.Index < 0 || option.Index >= len(p.info.Components) {
			return fmt.Errorf("invalid component index")
		}
		if _, ok := p.components[option.Index]; ok {
			return fmt.Errorf("duplicate component options")
		}
		coding, err := overrideCoding(p.coding, option, &budget)
		if err != nil {
			return fmt.Errorf("component %d: %w", option.Index, err)
		}
		var q quantization
		switch {
		case option.Quantization != nil:
			q, err = makeEncodingQuantization(option.Quantization, coding, &budget)
		case p.quant != nil:
			q = *p.quant
			if q.kind != 1 {
				if len(q.steps) < 3*coding.levels+1 {
					return fmt.Errorf("component %d requires more quantization steps", option.Index)
				}
				q.steps = q.steps[:3*coding.levels+1]
			}
			if (q.kind == 0) != coding.reversible {
				return fmt.Errorf("component %d quantization does not match wavelet", option.Index)
			}
		default:
			if err = budget.add(uint64(3*coding.levels+1), 16); err == nil {
				q = encodingQuantization(p.info.Components[option.Index].Precision, coding)
			}
		}
		if err != nil {
			return fmt.Errorf("component %d: %w", option.Index, err)
		}
		p.components[option.Index] = componentEncoding{coding: coding, quant: q}
	}
	if budget.used >= p.limits.MaxMemoryBytes {
		return &LimitError{Resource: "encoding parameter memory", Limit: p.limits.MaxMemoryBytes, Required: budget.used + 1}
	}
	p.limits.MaxMemoryBytes -= budget.used
	return nil
}

// prepareLayerBudgets 统计各瓦片的固定开销，供质量层码率分配使用
// 入参: ctx 上下文
// 返回: error 错误信息
func (p *encodingPlan) prepareLayerBudgets(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if p.tileRates || len(p.layers) == 0 || p.layers[0].BitsPerPixel == 0 {
		return nil
	}
	count := p.columns * p.rows
	memory := uint64(count)*16 + uint64(len(p.layers))*8
	if memory >= p.limits.MaxMemoryBytes {
		return &LimitError{Resource: "layer budget memory", Limit: p.limits.MaxMemoryBytes, Required: memory + 1}
	}
	costs := make([]tileLayerCost, count)
	totals := make([]uint64, len(p.layers))
	for index := range count {
		local := p.tilePlan(index)
		cost, err := local.tileLayerCost(ctx, index)
		if err != nil {
			return err
		}
		costs[index] = cost
		for layer := range p.layers {
			if err := ctx.Err(); err != nil {
				return err
			}
			bytes, err := emptyLayerCost(local, cost.packets, layer+1)
			if err != nil {
				return err
			}
			bytes, err = checkTotal("layer header bytes", bytes, cost.roi+local.parameterBytes, math.MaxUint64)
			if err != nil {
				return err
			}
			totals[layer], err = checkTotal("layer header bytes", totals[layer], bytes, math.MaxUint64)
			if err != nil {
				return err
			}
		}
	}
	p.tileCosts, p.layerCosts = costs, totals
	p.limits.MaxMemoryBytes -= memory
	return nil
}

// tileLayerCost 根据瓦片划分计算每层数据包数量及ROI标记的预留字节数
// 入参: ctx 上下文, index 瓦片索引
// 返回: tileLayerCost 数据包数量及ROI标记开销, error 错误信息
func (p encodingPlan) tileLayerCost(ctx context.Context, index int) (tileLayerCost, error) {
	var result tileLayerCost
	tile := p.tileBounds(index)
	for c, spec := range p.info.Components {
		if err := ctx.Err(); err != nil {
			return tileLayerCost{}, err
		}
		bounds := componentBounds(tile, spec)
		coding := p.componentCoding(c)
		for level, size := range coding.precincts {
			r := reduceBounds(bounds, coding.levels-level)
			if r.Empty() {
				continue
			}
			x := uint64(ceilDiv(r.Max.X, size.X) - r.Min.X/size.X)
			y := uint64(ceilDiv(r.Max.Y, size.Y) - r.Min.Y/size.Y)
			packets, err := checkedProduct("packet count", x, y, math.MaxUint64)
			if err != nil {
				return tileLayerCost{}, err
			}
			result.packets, err = checkTotal("packet count", result.packets, packets, math.MaxUint64)
			if err != nil {
				return tileLayerCost{}, err
			}
		}
		for _, area := range p.roi {
			if err := ctx.Err(); err != nil {
				return tileLayerCost{}, err
			}
			if componentBounds(area, spec).Overlaps(bounds) {
				result.roi += 7
				if len(p.info.Components) > 256 {
					result.roi++
				}
				break
			}
		}
	}
	return result, nil
}

// setROI 裁剪感兴趣区域，并按码块所需编码遍数确定默认质量层数
// 入参: regions 参考网格区域
// 返回: error 错误信息
func (p *encodingPlan) setROI(regions []image.Rectangle) error {
	count := 0
	for _, region := range regions {
		if region.Overlaps(p.info.Bounds) {
			count++
		}
	}
	if count == 0 {
		return nil
	}
	memory, err := checkedProduct("ROI region memory", uint64(count), 32, p.limits.MaxMemoryBytes)
	if err != nil {
		return err
	}
	if memory == p.limits.MaxMemoryBytes {
		return &LimitError{Resource: "ROI region memory", Limit: p.limits.MaxMemoryBytes, Required: memory + 1}
	}
	p.limits.MaxMemoryBytes -= memory
	p.roi = make([]image.Rectangle, 0, count)
	for _, region := range regions {
		if region.Overlaps(p.info.Bounds) {
			p.roi = append(p.roi, region.Intersect(p.info.Bounds))
		}
	}
	if len(p.layers) == 0 {
		for c := range p.info.Components {
			quant := p.componentQuantization(c)
			for _, step := range quant.steps {
				planes := quant.guard + step.exponent - 1
				p.layerCount = max(p.layerCount, ceilDiv(max(0, 6*planes-2), 164))
			}
		}
	}
	return nil
}

// allocateLayers 预提取并排序全局唯一候选斜率表，将实际包头长度计入码率预算选择各质量层截断点
// 入参: ctx 上下文, plan 编码参数, index 瓦片索引
// 返回: error 错误信息
func (t *tileEncoding) allocateLayers(ctx context.Context, plan encodingPlan, index int) error {
	if len(t.rates) == 0 {
		return nil
	}
	targets, err := t.layerTargets(ctx, plan, index)
	if err != nil {
		return err
	}
	defer func() { t.budget.used -= uint64(len(targets)) * 8 }()
	if err := t.budget.add(uint64(t.blockCount), uint64(plan.layerCount)*24); err != nil {
		return err
	}
	t.layerCount = plan.layerCount
	t.layerPts = make([]ratePoint, t.blockCount*plan.layerCount)
	totalSlopes := 0
	for b := range t.rates {
		if n := len(t.rates[b].points); n > 1 {
			totalSlopes += n - 1
		}
	}
	slopeMem := uint64(totalSlopes) * 16
	if err := t.budget.add(1, slopeMem); err != nil {
		return err
	}
	defer func() { t.budget.used -= slopeMem }()
	allSlopes := make([]float64, totalSlopes)
	candidates := make([]float64, 0, totalSlopes)
	pos := 0
	for b := range t.rates {
		if b&255 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		points := t.rates[b].points
		if len(points) <= 1 {
			continue
		}
		slopes := allSlopes[pos : pos+len(points)-1]
		pos += len(points) - 1
		for i := 1; i < len(points); i++ {
			a, pt := points[i-1], points[i]
			slope := (a.distortion - pt.distortion) / float64(pt.rate-a.rate)
			slopes[i-1] = slope
			candidates = append(candidates, slope)
		}
		t.rates[b].slopes = slopes
	}
	slices.Sort(candidates)
	candidates = slices.Compact(candidates)
	for layer := range plan.layerCount {
		var options Layer
		if len(plan.layers) > 0 {
			options = plan.layers[layer]
		}
		if options.BitsPerPixel == 0 {
			t.selectLayer(layer, 0, true)
			if layer == plan.layerCount-1 && len(t.prefixes) > 0 {
				for b, points := range t.prefixes {
					if len(points) > 0 && t.layerPts[b*t.layerCount+layer].passes != len(points)-1 {
						return FormatError("ROI quality layers cannot contain all coding passes")
					}
				}
			}
			continue
		}
		target := targets[layer]
		partial := plan
		partial.layerCount = layer + 1
		t.selectLayer(layer, 0, true)
		length, err := t.layerSize(ctx, partial)
		if err != nil {
			return err
		}
		if length <= target {
			continue
		}
		t.restoreLayer(layer)
		length, err = t.layerSize(ctx, partial)
		if err != nil {
			return err
		}
		if length > target {
			return fmt.Errorf("quality layer %d: %w", layer+1, &LimitError{Resource: "encoded layer bytes", Limit: target, Required: length})
		}
		lo, hi := 0, len(candidates)
		for lo < hi {
			mid := lo + (hi-lo)/2
			t.selectLayer(layer, candidates[mid], false)
			length, err = t.layerSize(ctx, partial)
			if err != nil {
				return err
			}
			if length <= target {
				hi = mid
			} else {
				lo = mid + 1
			}
		}
		if hi == len(candidates) {
			t.restoreLayer(layer)
		} else {
			t.selectLayer(layer, candidates[hi], false)
		}
	}
	return ctx.Err()
}

// layerTargets 为后续质量层的空包和分段头预留空间，计算各层可用预算
// 入参: ctx 上下文, plan 编码参数, index 瓦片索引
// 返回: []uint64 各层字节上限，使用后须归还内存预算, error 错误信息
func (t *tileEncoding) layerTargets(ctx context.Context, plan encodingPlan, index int) ([]uint64, error) {
	if len(plan.layers) == 0 {
		return nil, nil
	}
	var packets uint64
	for _, component := range t.layouts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for _, resolution := range component.resolutions {
			var err error
			packets, err = checkTotal("packet count", packets, uint64(len(resolution.precincts)), math.MaxUint64)
			if err != nil {
				return nil, err
			}
		}
	}
	if err := t.budget.add(uint64(len(plan.layers)), 8); err != nil {
		return nil, err
	}
	targets := make([]uint64, len(plan.layers))
	complete := false
	defer func() {
		if !complete {
			t.budget.used -= uint64(len(targets)) * 8
		}
	}()
	margin := uint64(math.MaxUint64)
	roi := t.roiHeaderSize() + plan.parameterBytes
	for layer := len(plan.layers) - 1; layer >= 0; layer-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if plan.layers[layer].BitsPerPixel == 0 {
			continue
		}
		cost, err := emptyLayerCost(plan, packets, layer+1)
		if err != nil {
			return nil, err
		}
		cost, err = checkTotal("layer header bytes", cost, roi, math.MaxUint64)
		if err != nil {
			return nil, err
		}
		target := plan.layerBudget(plan.layers[layer].BitsPerPixel, index, layer)
		if cost > target {
			return nil, fmt.Errorf("quality layer %d: %w", layer+1, &LimitError{Resource: "encoded layer bytes", Limit: target, Required: cost})
		}
		margin = min(margin, target-cost)
		targets[layer] = cost + margin
	}
	complete = true
	return targets, nil
}

// selectLayer 使用预计算斜率表零除法选择码块截断点，保留前层结果并限制新增编码遍数
// 入参: layer 层索引, threshold 斜率阈值, full 是否忽略阈值并保留允许的最多编码遍
func (t *tileEncoding) selectLayer(layer int, threshold float64, full bool) {
	stride := t.layerCount
	hasPrefixes := len(t.prefixes) > 0
	for b := range t.blockCount {
		var selected ratePoint
		if full {
			for _, segment := range t.encoded[b].segments {
				selected.passes += segment.passes
				selected.rate += len(segment.data)
			}
		} else {
			rd := &t.rates[b]
			if len(rd.points) > 0 {
				k := 0
				for k < len(rd.slopes) && rd.slopes[k] >= threshold {
					k++
				}
				selected = rd.points[k]
			}
		}
		base := b * stride
		if layer > 0 && selected.passes < t.layerPts[base+layer-1].passes {
			selected = t.layerPts[base+layer-1]
		}
		if hasPrefixes {
			if points := t.prefixes[b]; len(points) > 0 {
				limit := 164
				if layer > 0 {
					limit += t.layerPts[base+layer-1].passes
				}
				if selected.passes > limit {
					selected = points[limit]
				}
			}
		}
		t.layerPts[base+layer] = selected
	}
}

// restoreLayer 撤销当前层新增的编码遍，恢复上一层的截断点
// 入参: layer 层索引
func (t *tileEncoding) restoreLayer(layer int) {
	stride := t.layerCount
	if layer == 0 {
		for b := range t.blockCount {
			t.layerPts[b*stride] = ratePoint{}
		}
		return
	}
	for b := range t.blockCount {
		base := b * stride
		t.layerPts[base+layer] = t.layerPts[base+layer-1]
	}
}

// layerSize 计算当前瓦片各质量层的字节预算，包含长度表和集中包头的预留开销
// 入参: ctx 上下文, plan 包含当前质量层范围的编码参数
// 返回: uint64 字节预算, error 错误信息
func (t *tileEncoding) layerSize(ctx context.Context, plan encodingPlan) (uint64, error) {
	parts, packets := uint64(1), uint64(0)
	var tables uint64
	var mainLengths uint64
	var table packetLengthEncoding
	var packed packedHeaderEncoding
	length, _, err := t.measurePackets(ctx, plan, func(length uint64, header int) error {
		if plan.partPackets > 0 && packets == uint64(plan.partPackets) {
			parts++
			packets = 0
			tables += table.length + uint64(packed.markers)*5
			table = packetLengthEncoding{}
			packed = packedHeaderEncoding{}
		}
		packets++
		if parts > 255 {
			return &LimitError{Resource: "encoded tile-parts", Limit: 255, Required: parts}
		}
		if plan.ppt || plan.ppm {
			if _, err := packed.add(header); err != nil {
				return err
			}
			length -= uint64(header)
		}
		if plan.plt {
			if err := table.add(length, nil); err != nil {
				return err
			}
		}
		if plan.plm {
			mainLengths += uint64(max(1, (bits.Len64(length)+6)/7))
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	length += 14*parts + t.roiHeaderSize() + plan.parameterBytes + tables + table.length + uint64(packed.markers)*5
	if plan.plm {
		length += mainLengths + parts*6
	}
	if plan.ppm {
		length += parts * 9
	}
	return length, nil
}

// layerBudget 预留公共头部和各瓦片必要开销，再按面积分配剩余字节预算
// 入参: rate 每像素位数, index 瓦片索引, layer 质量层索引
// 返回: uint64 当前瓦片字节上限
func (p encodingPlan) layerBudget(rate float64, index, layer int) uint64 {
	pixels := uint64(p.info.Bounds.Dx()) * uint64(p.info.Bounds.Dy())
	bounds := p.tileBounds(index)
	area := uint64(bounds.Dx()) * uint64(bounds.Dy())
	if p.tileRates {
		return p.tileLayerBudget(rate, area, pixels)
	}
	size := math.Floor(rate * float64(pixels) / 8)
	if size <= float64(p.headerBytes) {
		return 0
	}
	target := uint64(math.MaxUint64)
	if size < 0x1p64 {
		target = uint64(size)
	}
	target -= p.headerBytes
	var base uint64
	if len(p.layerCosts) > 0 {
		if target < p.layerCosts[layer] {
			return 0
		}
		cost := p.tileCosts[index]
		var err error
		base, err = emptyLayerCost(p, cost.packets, layer+1)
		if err != nil {
			return 0
		}
		base += cost.roi + p.parameterBytes
		target -= p.layerCosts[layer]
	}
	hi, lo := bits.Mul64(target, area)
	budget, _ := bits.Div64(hi, lo, pixels)
	return base + budget
}

// tileLayerBudget 按瓦片码率计算字节预算，扣除按面积分摊并向上取整的公共头部开销
// 入参: rate 每像素位数, area 瓦片像素数, pixels 图像像素数
// 返回: uint64 瓦片字节上限
func (p encodingPlan) tileLayerBudget(rate float64, area, pixels uint64) uint64 {
	hi, lo := bits.Mul64(p.headerBytes, area)
	header, remainder := bits.Div64(hi, lo, pixels)
	if remainder != 0 {
		header++
	}
	size := math.Floor(rate * float64(area) / 8)
	if size <= float64(header) {
		return 0
	}
	if size >= 0x1p64 {
		return math.MaxUint64 - header
	}
	return uint64(size) - header
}

// rateWeight 返回子带的重建误差权重，可逆小波变换按线性变换近似计算
// 入参: resolution 分辨率级, orientation 子带方向
// 返回: float64 子带失真权重
func (c codingStyle) rateWeight(resolution int, orientation bandOrientation) float64 {
	wavelet := Wavelet97
	if c.reversible {
		wavelet = Wavelet53
	}
	level := c.levels
	if orientation != 0 {
		level = c.levels - resolution + 1
	}
	return waveletRateWeights[wavelet][level][orientation]
}

// componentRateWeight 根据分量逆变换矩阵各列的平方和计算失真权重，忽略可逆变换的整数舍入
// 入参: index 分量索引
// 返回: float64 分量失真权重
func (p encodingPlan) componentRateWeight(index int) float64 {
	if !p.mct || index >= 3 {
		return 1
	}
	if index == 0 {
		return 3
	}
	if p.componentCoding(index).reversible {
		return 0.25*0.25 + 0.25*0.25 + 0.75*0.75
	}
	if index == 1 {
		return 0.34413*0.34413 + 1.772*1.772
	}
	return 1.402*1.402 + 0.71414*0.71414
}
