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

// Package j2kgo 高性能、零依赖、纯 Go 语言 J2K 图像编解码库
package j2kgo

import (
	"context"
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"math/bits"
)

// 图像封装格式定义
const (
	FormatJP2 Format = iota // JP2封装
	FormatJ2K               // JPEG2000裸码流
)

// 数据包渐进顺序定义
const (
	LRCP Progression = iota // 质量层、分辨率、分量、位置
	RLCP                    // 分辨率、质量层、分量、位置
	RPCL                    // 分辨率、位置、分量、质量层
	PCRL                    // 位置、分量、分辨率、质量层
	CPRL                    // 分量、位置、分辨率、质量层
)

// 小波变换类型定义
const (
	Wavelet53 Wavelet = iota // 可逆5/3变换
	Wavelet97                // 不可逆9/7变换
)

// 码块编码方式标志定义
const (
	CodeBlockBypass       CodeBlockStyle = 1 << iota // 选择性算术编码旁路
	CodeBlockReset                                   // 编码遍结束后重置上下文
	CodeBlockTerminate                               // 每个编码遍独立终止
	CodeBlockCausal                                  // 垂直因果上下文
	CodeBlockPredictable                             // 可预测终止
	CodeBlockSegmentation                            // 清理遍分段符号
)

// 子带量化方式定义
const (
	QuantizationNone      QuantizationStyle = iota // 不量化
	QuantizationDerived                            // 由LL子带步长派生
	QuantizationExpounded                          // 各子带独立指定步长
)

// 图像颜色空间枚举定义
const (
	ColorUnknown ColorSpace = 0  // 未指定颜色空间
	ColorSRGB    ColorSpace = 16 // sRGB
	ColorGray    ColorSpace = 17 // 灰度
	ColorSYCC    ColorSpace = 18 // sYCC
)

// 编码分量变换方式定义
const (
	ColorTransformAuto         ColorTransform = iota // 按小波类型和分量布局自动选择
	ColorTransformNone                               // 不进行分量变换
	ColorTransformReversible                         // 可逆分量变换
	ColorTransformIrreversible                       // 不可逆分量变换
)

// JP2图像通道类型定义
const (
	ChannelColor         ChannelType = iota  // 颜色通道
	ChannelOpacity                           // 不透明度通道
	ChannelPremultiplied                     // 对应预乘颜色的不透明度通道
	ChannelUnspecified   ChannelType = 65535 // 未指定类型
)

// Format 图像封装格式
type Format uint8

// Progression 数据包渐进顺序
type Progression uint8

// Wavelet 小波变换，零值使用可逆5/3变换
type Wavelet uint8

// CodeBlockStyle 码块编码方式，可按位组合，零值使用默认算术编码
type CodeBlockStyle uint8

// QuantizationStyle 子带量化方式
type QuantizationStyle uint8

// Quantization 指定量化方式、保护位数及子带参数
// Steps以LL开头，其余子带按分辨率从低到高排列HL、LH、HH；派生量化仅指定LL
type Quantization struct {
	Style     QuantizationStyle
	GuardBits uint8
	Steps     []QuantizationStep
}

// QuantizationStep 表示量化步长的指数与尾数
// Exponent取值0至31，Mantissa取值0至2047；无量化时Mantissa须为零
type QuantizationStep struct {
	Exponent uint8
	Mantissa uint16
}

// ColorSpace 图像颜色空间，零值表示未知
type ColorSpace uint32

// ColorTransform 编码时使用的分量变换，作用于前三个分量，零值自动选择
type ColorTransform uint8

// DecodeOptions 解码选项，零值使用完整分辨率、全部质量层及默认资源限制
// Reduce为0至32的分辨率缩减级数，MaxLayers为非负的质量层上限，零值读取全部质量层
// Workers限制并发数，零值自动选择，内存不足时降低并发；ColorSpace仅指定裸码流的颜色空间
// 设置Warning后允许修正偏小的瓦片分段总数，或忽略与实际分段矛盾的TLM索引，并通过回调报告
type DecodeOptions struct {
	Reduce     int
	MaxLayers  int
	Workers    int
	Limits     Limits
	ColorSpace ColorSpace
	Warning    func(error)
}

// EncodeOptions 编码选项，零值输出无损JP2，分解级数为nil时自动选择
// TileOrigin指定瓦片网格起点，nil时使用图像起点，首个瓦片须覆盖图像起点
// TilePartPackets限制每个瓦片分段的数据包数，零值不分段；Quantization为nil时自动生成量化参数
// ROI指定输出参考网格中的优先编码区域，超出图像的部分不参与编码
// SOP在每个数据包前写入起始标记，EPH在每个数据包头后写入结束标记
// TLM、PLM分别在主头中写入瓦片分段长度表和数据包长度表，均需预编码以统计长度
// PLM要求每个瓦片分段的包长编码不超过255字节；PLT在瓦片分段头中写入数据包长度表
// PPT将数据包头集中写入所属瓦片分段头；PPM将全部数据包头集中写入主头，需预编码且不可与PPT同时启用
// Metadata仅用于JP2，按顺序写入文件顶层；未指定时不添加XML、UUID或版权元数据
// Workers限制并发数，零值自动选择，内存不足时降低并发
type EncodeOptions struct {
	Format              Format
	Wavelet             Wavelet
	DecompositionLevels *int
	TileSize            image.Point
	TileOrigin          *image.Point
	TilePartPackets     int
	CodeBlockSize       image.Point
	CodeBlockStyle      CodeBlockStyle
	Quantization        *Quantization
	Components          []ComponentOptions
	Tiles               []TileOptions
	PrecinctSizes       []image.Point
	Progression         Progression
	ProgressionChanges  []ProgressionChange
	ColorTransform      ColorTransform
	ROI                 []image.Rectangle
	Layers              []Layer
	SOP                 bool
	EPH                 bool
	TLM                 bool
	PLM                 bool
	PLT                 bool
	PPT                 bool
	PPM                 bool
	Workers             int
	Metadata            []MetadataBox
	Limits              Limits
}

// ComponentOptions 指定单个分量的编码参数，未设置的选项沿用所在图像或瓦片的默认参数
// 分解级数与默认值不同时，若未指定PrecinctSizes，则使用32768×32768
// 默认量化参数不足以覆盖该分量的子带时，须单独设置Quantization
type ComponentOptions struct {
	Index               int
	Wavelet             *Wavelet
	DecompositionLevels *int
	CodeBlockSize       image.Point
	CodeBlockStyle      *CodeBlockStyle
	PrecinctSizes       []image.Point
	Quantization        *Quantization
}

// TileOptions 指定单个瓦片的编码参数，Index按瓦片网格从左到右、从上到下编号
// 指针为nil或尺寸为零时沿用全局选项；分解级数改变且未指定区域尺寸时使用32768×32768
// Components、ProgressionChanges、ROI和Layers为nil时沿用全局列表，非nil时替换整个列表
// 任一瓦片单独指定Layers时，各瓦片按自身像素数计算字节预算，公共头部开销按面积分摊
type TileOptions struct {
	Index               int
	Wavelet             *Wavelet
	DecompositionLevels *int
	CodeBlockSize       image.Point
	CodeBlockStyle      *CodeBlockStyle
	Quantization        *Quantization
	Components          []ComponentOptions
	PrecinctSizes       []image.Point
	Progression         *Progression
	ProgressionChanges  []ProgressionChange
	ColorTransform      *ColorTransform
	ROI                 []image.Rectangle
	Layers              []Layer
	TilePartPackets     *int
	SOP                 *bool
	EPH                 *bool
	PLT                 *bool
	PPT                 *bool
}

// ProgressionChange 指定数据包的渐进顺序和范围
// 范围包含起点、不包含终点，终点为零时使用对应上限
// 各范围按顺序处理，跳过已输出的数据包，所有范围须共同覆盖全部数据包
type ProgressionChange struct {
	Order           Progression
	ComponentStart  int
	ComponentEnd    int
	ResolutionStart int
	ResolutionEnd   int
	LayerEnd        int
}

// Layer 指定质量层的累计目标码率，各层码率递增，末层为零时保留全部编码遍
// BitsPerPixel按参考网格计算总码率，包含容器及头部开销，逐瓦片分配预算
// 使用不可逆变换时，即使保留全部编码遍也不能保证无损
// 启用ROI且未指定质量层时自动分层；末层码率为零时，层数须足以容纳全部编码遍
type Layer struct {
	BitsPerPixel float64
}

// FormatError 码流或容器格式错误
type FormatError string

// UnsupportedError 表示尚不支持的格式特性
type UnsupportedError string

// LimitError 表示资源用量超出限制
type LimitError struct {
	Resource string
	Limit    uint64
	Required uint64
}

// Limits 限制库内资源用量，零值使用默认限制，不限制调用方或整个进程的内存
// 默认输入上限为1GiB、样本上限为2^30、内存上限为512MiB；各字段为零时分别采用默认值
type Limits struct {
	MaxInputBytes  uint64
	MaxSamples     uint64
	MaxMemoryBytes uint64
}

// Info 图像的参考网格、分量、颜色及可逆编码配置信息
type Info struct {
	Bounds            image.Rectangle
	Components        []ComponentInfo
	Channels          []ChannelInfo
	Mapping           []ChannelMapping
	Palette           []PaletteColumn
	ColorSpace        ColorSpace
	ICCProfile        []byte
	CaptureResolution Resolution
	DisplayResolution Resolution
	Reversible        bool
}

// ChannelType JP2通道类型
type ChannelType uint16

// ChannelInfo 描述JP2通道及其颜色关联，Association为零表示整幅图像
type ChannelInfo struct {
	Index       uint16
	Type        ChannelType
	Association uint16
}

// ComponentInfo 分量精度、采样间隔及配准偏移
// Precision为1至38位，XStep和YStep为1至255个参考网格点
// XOffset、YOffset以对应方向的采样间隔为单位，范围为[0,1)，不改变样本坐标
type ComponentInfo struct {
	Precision uint8
	Signed    bool
	XStep     uint8
	YStep     uint8
	XOffset   float64
	YOffset   float64
}

// Raster 保存图像元数据及未经显示颜色转换的原始分量
// 由NewRaster或解码方法创建；并发读取不修改样本时无需额外同步
type Raster struct {
	info       Info
	components []Component
	extent     image.Rectangle
	pooled     bool
}

// Component 按精度紧凑存储原始样本，坐标位于分量网格
type Component struct {
	info    ComponentInfo
	bounds  image.Rectangle
	storage image.Rectangle
	data    []byte
	width   int
	stride  int
	fastW   uint
	fastH   uint
}

// capabilityHeader 校验主头中能力与Profile标记的结构及顺序
type capabilityHeader struct {
	rsiz    uint16
	cap     bool
	profile bool
	closed  bool
}

// NewRaster 创建原始图像并复制元数据
// 入参: info 图像信息, limits 资源限制
// 返回: *Raster 原始图像, error 错误信息
func NewRaster(info Info, limits Limits) (*Raster, error) {
	return newRaster(info, limits)
}

// checkedProduct 检查尺寸乘积及资源上限
// 入参: resource 资源名称, a 乘数, b 乘数, limit 上限
// 返回: uint64 乘积, error 错误信息
func checkedProduct(resource string, a, b, limit uint64) (uint64, error) {
	if b != 0 && a > math.MaxUint64/b {
		return 0, &LimitError{Resource: resource, Limit: limit, Required: math.MaxUint64}
	}
	n := a * b
	if n > limit {
		return 0, &LimitError{Resource: resource, Limit: limit, Required: n}
	}
	return n, nil
}

// checkTotal 检查累计资源用量
// 入参: resource 资源名称, used 当前用量, added 新增用量, limit 上限
// 返回: uint64 累计用量, error 错误信息
func checkTotal(resource string, used, added, limit uint64) (uint64, error) {
	if added > math.MaxUint64-used {
		return 0, &LimitError{Resource: resource, Limit: limit, Required: math.MaxUint64}
	}
	total := used + added
	if total > limit {
		return 0, &LimitError{Resource: resource, Limit: limit, Required: total}
	}
	return total, nil
}

// appendBudgeted 在预算内追加单个元素，计入扩容时新旧缓冲的峰值内存
// 入参: values 原切片, item 新增元素, budget 内存预算, size 单项字节上限
// 返回: []T 追加后的切片, error 错误信息
func appendBudgeted[T any](values []T, item T, budget *layoutBudget, size uint64) ([]T, error) {
	if budget == nil || len(values) < cap(values) {
		return append(values, item), nil
	}
	result, err := growBudgeted(values, 1, budget, size)
	if err != nil {
		return values, err
	}
	return append(result, item), nil
}

// appendBudgetedSlice 在预算内批量追加切片元素，计入扩容时新旧缓冲的峰值内存
// 入参: values 原切片, added 新增元素切片, budget 内存预算, size 单项字节上限
// 返回: []T 追加后的切片, error 错误信息
func appendBudgetedSlice[T any](values, added []T, budget *layoutBudget, size uint64) ([]T, error) {
	if budget == nil || len(added) <= cap(values)-len(values) {
		return append(values, added...), nil
	}
	result, err := growBudgeted(values, len(added), budget, size)
	if err != nil {
		return values, err
	}
	return append(result, added...), nil
}

// growBudgeted 为切片预留新增元素的容量，将扩容峰值计入内存预算
// 入参: values 原切片, added 新增元素数量, budget 内存预算, size 单项字节上限
// 返回: []T 长度不变的切片, error 错误信息
func growBudgeted[T any](values []T, added int, budget *layoutBudget, size uint64) ([]T, error) {
	if added <= cap(values)-len(values) {
		return values, nil
	}
	maximum := uint64(^uint(0)>>1) / max(size, 1)
	count, err := checkTotal("buffer entries", uint64(len(values)), uint64(added), maximum)
	if err != nil {
		return values, err
	}
	capacity := max(count, min(uint64(cap(values))*2, maximum))
	if err := budget.add(capacity, size); err != nil {
		capacity = count
		if err := budget.add(capacity, size); err != nil {
			return values, err
		}
	}
	result := make([]T, len(values), int(capacity))
	copy(result, values)
	budget.used -= uint64(cap(values)) * size
	return result, nil
}

// hasRegistration 检查是否需要写入分量配准标记
// 入参: info 图像信息
// 返回: bool 是否存在非零偏移
func hasRegistration(info Info) bool {
	for _, c := range info.Components {
		if c.XOffset != 0 || c.YOffset != 0 {
			return true
		}
	}
	return false
}

// registeredCoordinate 根据采样间隔和配准偏移计算分量坐标，采用零阶保持采样
// 入参: coordinate 参考网格坐标, step 采样间隔, offset 配准偏移，以采样间隔为单位
// 返回: int 分量坐标
func registeredCoordinate(coordinate int, step uint8, offset float64) int {
	if offset == 0 {
		return coordinate / int(step)
	}
	return int(math.Floor(float64(coordinate)/float64(step) - offset))
}

// newRaster 在资源限制内分配原始图像
// 入参: info 图像信息, limits 资源限制
// 返回: *Raster 原始图像, error 错误信息
func newRaster(info Info, limits Limits) (*Raster, error) {
	return newRasterContext(context.Background(), info, limits)
}

// newRasterContext 在资源限制内分配原始图像，支持取消操作
// 入参: ctx 上下文, info 图像信息, limits 资源限制
// 返回: *Raster 原始图像, error 错误信息
func newRasterContext(ctx context.Context, info Info, limits Limits) (*Raster, error) {
	return newRasterExtent(ctx, info, info.Bounds, 0, limits)
}

// newRasterExtent 为目标区域和显示所需的相邻样本分配内存，并调整配准偏移
// 入参: ctx Context, info 区域信息, extent 缩减后的完整参考网格, reduce 缩减级数, limits 资源限制
// 返回: *Raster 原始图像, error 错误信息
func newRasterExtent(ctx context.Context, info Info, extent image.Rectangle, reduce int, limits Limits) (*Raster, error) {
	return newRasterExtentPooled(ctx, info, extent, reduce, limits, false)
}

// newRasterExtentPooled 按是否池化选项为目标区域与显示邻域分配分量平面缓冲
// 入参: ctx Context, info 区域信息, extent 缩减后的完整参考网格, reduce 缩减级数, limits 资源限制, pooled 是否从有界平面池借用缓冲
// 返回: *Raster 原始图像, error 错误信息
func newRasterExtentPooled(ctx context.Context, info Info, extent image.Rectangle, reduce int, limits Limits, pooled bool) (*Raster, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	limits = limits.normalized()
	memory := rasterMetadataSize(info)
	if memory > limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "memory", Limit: limits.MaxMemoryBytes, Required: memory}
	}
	if err := validateInfo(info); err != nil {
		return nil, err
	}
	if !info.Bounds.In(extent) || extent.Min.X < 0 || extent.Min.Y < 0 || uint64(extent.Max.X) > 0xffffffff || uint64(extent.Max.Y) > 0xffffffff || reduce < 0 || reduce > 32 {
		return nil, FormatError("raster extent or reduction")
	}
	r := &Raster{components: make([]Component, len(info.Components)), extent: extent, pooled: pooled}
	var err error
	r.info, err = cloneInfoContext(ctx, info)
	if err != nil {
		return nil, err
	}
	r.reduceRegistration(reduce)
	step := displayStep(r.info)
	var samples uint64
	for i, spec := range r.info.Components {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		bounds := componentBounds(info.Bounds, spec)
		storage := displaySampleBounds(info.Bounds, extent, spec, step)
		n, err := checkedProduct("samples", uint64(storage.Dx()), uint64(storage.Dy()), limits.MaxSamples)
		if err != nil {
			return nil, err
		}
		samples, err = checkTotal("samples", samples, n, limits.MaxSamples)
		if err != nil {
			return nil, err
		}
		width := sampleWidth(spec.Precision)
		bytes, err := checkedProduct("memory", n, uint64(width), min(limits.MaxMemoryBytes, uint64(^uint(0)>>1)))
		if err != nil {
			return nil, err
		}
		memory, err = checkTotal("memory", memory, bytes, limits.MaxMemoryBytes)
		if err != nil {
			return nil, err
		}
		stride := storage.Dx()
		var fastW, fastH uint
		if width == 1 && !spec.Signed && bounds.Min == (image.Point{}) && storage.Min == (image.Point{}) {
			fastW = uint(bounds.Max.X)
			fastH = uint(bounds.Max.Y)
		}
		r.components[i] = Component{
			info:    spec,
			bounds:  bounds,
			storage: storage,
			width:   width,
			stride:  stride,
			fastW:   fastW,
			fastH:   fastH,
		}
	}
	for i := range r.components {
		if err := ctx.Err(); err != nil {
			r.release()
			return nil, err
		}
		c := &r.components[i]
		size := c.storage.Dx() * c.storage.Dy() * c.width
		if pooled {
			c.data = acquireBytePlane(size, true)
		} else {
			c.data = make([]byte, size)
		}
	}
	if err := ctx.Err(); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

// rasterMetadataSize 估算图像及分量元数据所需的内存上限
// 入参: info 图像信息
// 返回: uint64 字节数
func rasterMetadataSize(info Info) uint64 {
	return 256 + uint64(len(info.Components))*160 + colorMetadataSize(info)
}

// validateInfo 检查参考网格与分量描述
// 入参: info 图像信息
// 返回: error 错误信息
func validateInfo(info Info) error {
	if err := validateResolution(info.CaptureResolution); err != nil {
		return err
	}
	if err := validateResolution(info.DisplayResolution); err != nil {
		return err
	}
	b := info.Bounds
	if b.Empty() || b.Min.X < 0 || b.Min.Y < 0 || uint64(b.Max.X) > 0xffffffff || uint64(b.Max.Y) > 0xffffffff {
		return FormatError("image bounds")
	}
	if len(info.Components) == 0 || len(info.Components) > 16384 {
		return FormatError("component count")
	}
	for _, c := range info.Components {
		if c.Precision == 0 || c.Precision > 38 || c.XStep == 0 || c.YStep == 0 {
			return FormatError("component precision or sampling")
		}
		if !(c.XOffset >= 0 && c.XOffset < 1 && c.YOffset >= 0 && c.YOffset < 1) {
			return FormatError("component registration offset")
		}
	}
	if err := validateMapping(info); err != nil {
		return err
	}
	return validateChannels(info)
}

// cloneInfo 复制图像元数据
// 入参: info 原始信息
// 返回: Info 图像信息副本
func cloneInfo(info Info) Info {
	result, _ := cloneInfoContext(context.Background(), info)
	return result
}

// cloneInfoContext 分段复制元数据，支持取消操作
// 入参: ctx 上下文, info 原始信息
// 返回: Info 图像信息副本, error 错误信息
func cloneInfoContext(ctx context.Context, info Info) (Info, error) {
	result := info
	var err error
	if result.Components, err = cloneSliceContext(ctx, info.Components); err != nil {
		return Info{}, err
	}
	if result.Channels, err = cloneSliceContext(ctx, info.Channels); err != nil {
		return Info{}, err
	}
	if result.Mapping, err = cloneSliceContext(ctx, info.Mapping); err != nil {
		return Info{}, err
	}
	if result.Palette, err = cloneSliceContext(ctx, info.Palette); err != nil {
		return Info{}, err
	}
	for i := range result.Palette {
		if result.Palette[i].Values, err = cloneSliceContext(ctx, info.Palette[i].Values); err != nil {
			return Info{}, err
		}
	}
	if result.ICCProfile, err = cloneSliceContext(ctx, info.ICCProfile); err != nil {
		return Info{}, err
	}
	return result, nil
}

// colorMetadataSize 计算颜色、通道及调色板的存储预算
// 入参: info 图像信息
// 返回: uint64 字节数
func colorMetadataSize(info Info) uint64 {
	size := uint64(len(info.ICCProfile)) + uint64(len(info.Channels))*8 + uint64(len(info.Mapping))*8 + uint64(len(info.Palette))*32
	for _, column := range info.Palette {
		size += uint64(len(column.Values)) * 8
	}
	return size
}

// sampleRange 根据精度和符号标志计算样本取值范围
// 入参: info 分量信息
// 返回: int64 最小值, int64 最大值
func sampleRange(info ComponentInfo) (int64, int64) {
	if info.Signed {
		half := int64(1) << (info.Precision - 1)
		return -half, half - 1
	}
	return 0, int64(1)<<info.Precision - 1
}

// sampleWidth 计算存储一个样本所需的字节数
// 入参: precision 样本精度
// 返回: int 单个样本的字节数
func sampleWidth(precision uint8) int {
	switch {
	case precision <= 8:
		return 1
	case precision <= 16:
		return 2
	case precision <= 32:
		return 4
	default:
		return 8
	}
}

// componentBounds 将参考网格边界映射到分量网格
// 入参: bounds 参考网格边界, spec 分量信息
// 返回: image.Rectangle 分量网格边界
func componentBounds(bounds image.Rectangle, spec ComponentInfo) image.Rectangle {
	return image.Rectangle{
		Min: image.Pt(ceilDiv(bounds.Min.X, int(spec.XStep)), ceilDiv(bounds.Min.Y, int(spec.YStep))),
		Max: image.Pt(ceilDiv(bounds.Max.X, int(spec.XStep)), ceilDiv(bounds.Max.Y, int(spec.YStep))),
	}
}

// ceilDiv 计算非负整数除法的向上取整值，避免加法溢出
// 入参: n 被除数, d 除数
// 返回: int 向上取整后的商
func ceilDiv(n, d int) int { return n/d + min(n%d, 1) }

// copyContext 分段复制切片，复制长度不超过任一切片长度，支持取消操作
// 入参: ctx 上下文, dst 目标缓冲, src 原始数据
// 返回: error 错误信息
func copyContext[T any](ctx context.Context, dst, src []T) error {
	count := min(len(dst), len(src))
	for start := 0; start < count; {
		if err := ctx.Err(); err != nil {
			return err
		}
		end := start + min(8192, count-start)
		copy(dst[start:end], src[start:end])
		start = end
	}
	return ctx.Err()
}

// cloneSliceContext 分配独立切片并分段复制，空切片返回nil
// 入参: ctx 上下文, src 原始数据
// 返回: []T 独立副本, error 错误信息
func cloneSliceContext[T any](ctx context.Context, src []T) ([]T, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(src) == 0 {
		return nil, nil
	}
	dst := make([]T, len(src))
	if err := copyContext(ctx, dst, src); err != nil {
		return nil, err
	}
	return dst, nil
}

// Error 返回错误描述
// 返回: string 错误描述
func (e FormatError) Error() string { return "invalid format: " + string(e) }

// Error 返回错误描述
// 返回: string 错误描述
func (e UnsupportedError) Error() string { return "unsupported: " + string(e) }

// Error 返回错误描述
// 返回: string 错误描述
func (e *LimitError) Error() string {
	return fmt.Sprintf("%s limit exceeded: need %d, limit %d", e.Resource, e.Required, e.Limit)
}

// Info 返回独立的图像信息副本
// 返回: Info 图像信息
func (r *Raster) Info() Info { return cloneInfo(r.info) }

// Bounds 返回参考网格边界
// 返回: image.Rectangle 图像边界
func (r *Raster) Bounds() image.Rectangle { return r.info.Bounds }

// Component 返回指定分量，索引越界时返回nil
// 返回值与原图共享样本，修改时须由调用方协调并发访问
// 入参: index 分量索引
// 返回: *Component 分量
func (r *Raster) Component(index int) *Component {
	if index < 0 || index >= len(r.components) {
		return nil
	}
	return &r.components[index]
}

// Clone 复制图像元数据及全部样本，原图内存不计入本次复制的资源限制
// 入参: ctx 上下文, limits 资源限制
// 返回: *Raster 独立图像副本, error 错误信息
func (r *Raster) Clone(ctx context.Context, limits Limits) (*Raster, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("nil raster")
	}
	result, err := newRasterExtent(ctx, r.info, r.extent, 0, limits)
	if err != nil {
		return nil, err
	}
	for i, c := range r.components {
		if err := copyContext(ctx, result.components[i].data, c.data); err != nil {
			return nil, err
		}
	}
	return result, nil
}

// Info 返回分量信息
// 返回: ComponentInfo 分量信息
func (c *Component) Info() ComponentInfo { return c.info }

// Bounds 返回分量网格边界
// 返回: image.Rectangle 分量边界
func (c *Component) Bounds() image.Rectangle { return c.bounds }

// Sample 返回原始样本，坐标越界时返回零
// 入参: x 分量横坐标, y 分量纵坐标
// 返回: int64 样本值
func (c *Component) Sample(x, y int) int64 {
	if uint(x) < c.fastW && uint(y) < c.fastH {
		return int64(c.data[y*c.stride+x])
	}
	return c.sampleBoundsSlow(x, y)
}

// sampleBoundsSlow 校验边界并读取宽位深或有符号分量的样本值
// 入参: x 分量横坐标, y 分量纵坐标
// 返回: int64 样本值
func (c *Component) sampleBoundsSlow(x, y int) int64 {
	if x < c.bounds.Min.X || x >= c.bounds.Max.X || y < c.bounds.Min.Y || y >= c.bounds.Max.Y {
		return 0
	}
	return c.sampleSlow(x, y)
}

// SetSample 设置原始样本，拒绝越界坐标及超出精度范围的值
// 入参: x 分量横坐标, y 分量纵坐标, value 样本值
// 返回: error 错误信息
func (c *Component) SetSample(x, y int, value int64) error {
	if !image.Pt(x, y).In(c.bounds) {
		return fmt.Errorf("sample coordinate out of bounds")
	}
	lo, hi := sampleRange(c.info)
	if value < lo || value > hi {
		return fmt.Errorf("sample %d outside [%d, %d]", value, lo, hi)
	}
	c.setSample(x, y, value)
	return nil
}

// normalized 补充未设置的资源限制
// 返回: Limits 资源限制
func (l Limits) normalized() Limits {
	if l.MaxInputBytes == 0 {
		l.MaxInputBytes = 1 << 30
	}
	if l.MaxSamples == 0 {
		l.MaxSamples = 1 << 30
	}
	if l.MaxMemoryBytes == 0 {
		l.MaxMemoryBytes = 512 << 20
	}
	return l
}

// parse 读取CAP和PRF，允许忽略未被声明为解码必需的扩展能力
// 入参: segment 标记段
// 返回: bool 是否为能力或Profile标记, error 错误信息
func (h *capabilityHeader) parse(segment markerSegment) (bool, error) {
	switch segment.code {
	case markerCAP:
		if h.closed || h.cap || h.profile {
			return true, FormatError("CAP order or duplicate")
		}
		data := segment.data
		if len(data) < 6 || len(data) != 4+2*bits.OnesCount32(binary.BigEndian.Uint32(data)) {
			return true, FormatError("CAP length")
		}
		h.cap = true
		if h.rsiz&0x4000 != 0 {
			return true, UnsupportedError("required extended JPEG2000 capabilities")
		}
		return true, nil
	case markerPRF:
		if h.closed || h.profile || h.rsiz < 0x0fff {
			return true, FormatError("PRF order, duplicate or conflicting Rsiz")
		}
		data := segment.data
		if len(data) < 2 || len(data)%2 != 0 || binary.BigEndian.Uint16(data[len(data)-2:]) == 0 {
			return true, FormatError("PRF length or profile number")
		}
		h.profile = true
		return true, nil
	case markerCOD, markerCOC, markerTLM, markerPLM, markerQCD, markerQCC, markerRGN, markerPOC, markerPPM, markerCRG, markerCOM, markerSOT:
		h.closed = true
	}
	return false, nil
}

// complete 检查SIZ声明所要求的能力与Profile标记是否存在
// 返回: error 错误信息
func (h capabilityHeader) complete() error {
	if h.rsiz&0x4000 != 0 && !h.cap {
		return FormatError("Rsiz requires CAP")
	}
	if h.rsiz&0x0fff == 0x0fff && !h.profile {
		return FormatError("Rsiz requires PRF")
	}
	return nil
}

// readRegistration 读取分量配准偏移并检查重复标记，不改变编码网格
// 入参: data 标记内容
// 返回: error 错误信息
func (s *streamIndex) readRegistration(data []byte) error {
	if s.registration || len(data) != 4*len(s.info.Components) {
		return FormatError("component registration length or duplicate")
	}
	s.registration = true
	for i := range s.info.Components {
		c := &s.info.Components[i]
		c.XOffset = float64(binary.BigEndian.Uint16(data[4*i:])) / 65536
		c.YOffset = float64(binary.BigEndian.Uint16(data[4*i+2:])) / 65536
	}
	return nil
}

// registration 写入可选配准标记，偏移舍入至采样间隔的1/65536
// 入参: info 图像信息, limits 资源限制
// 返回: error 错误信息
func (w *codestreamWriter) registration(info Info, limits Limits) error {
	if !hasRegistration(info) {
		return nil
	}
	size := uint64(len(info.Components)) * 4
	if size > 65532 {
		return FormatError("component registration exceeds marker length")
	}
	if size > limits.MaxMemoryBytes {
		return &LimitError{Resource: "registration memory", Limit: limits.MaxMemoryBytes, Required: size}
	}
	data := make([]byte, int(size))
	for i, c := range info.Components {
		binary.BigEndian.PutUint16(data[4*i:], uint16(min(65535, math.Round(c.XOffset*65536))))
		binary.BigEndian.PutUint16(data[4*i+2:], uint16(min(65535, math.Round(c.YOffset*65536))))
	}
	return w.marker(markerCRG, data)
}

// reduceRegistration 调整降低分辨率后的分量配准偏移
// 入参: reduce 分辨率缩减级数
func (r *Raster) reduceRegistration(reduce int) {
	if reduce == 0 {
		return
	}
	for i := range r.info.Components {
		c := &r.info.Components[i]
		c.XOffset = math.Ldexp(c.XOffset, -reduce)
		c.YOffset = math.Ldexp(c.YOffset, -reduce)
		r.components[i].info = *c
	}
}

// release 将池化借用的内部临时平面缓冲归还至有界字节平面池
func (r *Raster) release() {
	if r == nil || !r.pooled {
		return
	}
	r.pooled = false
	for i := range r.components {
		if r.components[i].data != nil {
			releaseBytePlane(r.components[i].data)
			r.components[i].data = nil
		}
	}
}

// sample 读取已确认位于存储范围内的样本
// 入参: x 分量横坐标, y 分量纵坐标
// 返回: int64 样本值
func (c *Component) sample(x, y int) int64 {
	if c.fastW != 0 {
		return int64(c.data[y*c.stride+x])
	}
	return c.sampleSlow(x, y)
}

// sampleSlow 读取宽位深、有符号或非零原点分量的样本值
// 入参: x 分量横坐标, y 分量纵坐标
// 返回: int64 样本值
func (c *Component) sampleSlow(x, y int) int64 {
	offset := ((y-c.storage.Min.Y)*c.stride + x - c.storage.Min.X) * c.width
	var v uint64
	switch c.width {
	case 1:
		v = uint64(c.data[offset])
	case 2:
		v = uint64(binary.LittleEndian.Uint16(c.data[offset:]))
	case 4:
		v = uint64(binary.LittleEndian.Uint32(c.data[offset:]))
	case 8:
		v = binary.LittleEndian.Uint64(c.data[offset:])
	}
	if c.info.Signed {
		shift := 64 - c.info.Precision
		return int64(v<<shift) >> shift
	}
	return int64(v)
}

// setSample 写入已校验的样本，允许访问内部保留的邻域
// 入参: x 分量横坐标, y 分量纵坐标, value 样本值
func (c *Component) setSample(x, y int, value int64) {
	if c.fastW != 0 {
		c.data[y*c.stride+x] = byte(value)
		return
	}
	c.setSampleSlow(x, y, value)
}

// setSampleSlow 写入宽位深、有符号或非零原点样本
// 入参: x 分量横坐标, y 分量纵坐标, value 样本值
func (c *Component) setSampleSlow(x, y int, value int64) {
	offset := ((y-c.storage.Min.Y)*c.stride + x - c.storage.Min.X) * c.width
	switch c.width {
	case 1:
		c.data[offset] = byte(value)
	case 2:
		binary.LittleEndian.PutUint16(c.data[offset:], uint16(value))
	case 4:
		binary.LittleEndian.PutUint32(c.data[offset:], uint32(value))
	case 8:
		binary.LittleEndian.PutUint64(c.data[offset:], uint64(value))
	}
}
