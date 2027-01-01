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
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"image"
	"io"
	"math"
	"unicode/utf8"
)

// 通道映射方式定义
const (
	MappingDirect  MappingType = iota // 分量直接映射到通道
	MappingPalette                    // 分量作为调色板索引
)

// MetadataBox 保存JP2文件顶层的一个可选元数据框，不包含框头
// Type为四字节类型标识，支持"xml "、"uuid"、"uinf"和"jp2i"
// Data保留原始内容；XML文档、UUID关联数据和版权信息的含义由调用方处理
// XML内容由调用方保证良构，库不展开实体或验证供应方的元数据格式
type MetadataBox struct {
	Type string
	Data []byte
}

// MappingType 通道映射方式，分为直接映射和调色板映射
type MappingType uint8

// ChannelMapping 描述一个逻辑通道的分量来源及调色板列
type ChannelMapping struct {
	Component uint16
	Type      MappingType
	Column    uint8
}

// PaletteColumn 保存一列调色板的精度、符号及样本
type PaletteColumn struct {
	Precision uint8
	Signed    bool
	Values    []int64
}

// Resolution 表示JP2参考网格的物理分辨率，单位为每米网格点数，零值表示未指定
type Resolution struct {
	X float64
	Y float64
}

// componentLayout 保存瓦片分量在各分辨率级的分区信息
type componentLayout struct {
	bounds      image.Rectangle
	coding      codingStyle
	roi         uint8
	resolutions []resolutionLayout
}

// resolutionLayout 保存一个分辨率级的边界与区域
type resolutionLayout struct {
	bounds    image.Rectangle
	precincts []precinctLayout
}

// precinctLayout 保存区域的排序坐标、子带及下一质量层编号
type precinctLayout struct {
	position  image.Point
	bands     []packetBand
	nextLayer int
}

// layoutBudget 记录内存用量及分配上限
type layoutBudget struct {
	used  uint64
	limit uint64
}

// metadataType 判断框类型是否属于支持的顶层元数据
// 入参: kind 四字节类型标识
// 返回: bool 是否支持
func metadataType(kind string) bool {
	switch kind {
	case "xml ", "uuid", "uinf", "jp2i":
		return true
	}
	return false
}

// validateMetadataBox 校验元数据框的结构，不解释供应方定义的载荷
// 入参: ctx 上下文, box 元数据框
// 返回: error 错误信息
func validateMetadataBox(ctx context.Context, box MetadataBox) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	switch box.Type {
	case "xml ", "jp2i":
		return nil
	case "uuid":
		if len(box.Data) < 16 {
			return FormatError("UUID box length")
		}
		return nil
	case "uinf":
		return validateUUIDInfo(ctx, box.Data)
	default:
		return UnsupportedError("metadata box type")
	}
}

// validateUUIDInfo 校验UUID信息框中的标识列表和URL字段
// 入参: ctx 上下文, data 超框内容
// 返回: error 错误信息
func validateUUIDInfo(ctx context.Context, data []byte) error {
	h := headerReader{ctx: ctx, r: bytes.NewReader(data), limits: Limits{MaxInputBytes: uint64(len(data))}}
	var list, location bool
	for h.read < uint64(len(data)) {
		kind, end, err := h.box(uint64(len(data)))
		if err != nil {
			return err
		}
		payload := data[h.read:end]
		switch kind {
		case "ulst":
			if list || len(payload) < 2 || len(payload) != 2+16*int(binary.BigEndian.Uint16(payload)) {
				return FormatError("UUID list length or duplicate")
			}
			list = true
		case "url ":
			if location || len(payload) < 5 || binary.BigEndian.Uint32(payload) != 0 || payload[len(payload)-1] != 0 || bytes.IndexByte(payload[4:len(payload)-1], 0) >= 0 || !utf8.Valid(payload[4:len(payload)-1]) {
				return FormatError("UUID URL box")
			}
			location = true
		}
		if err := h.skip(end - h.read); err != nil {
			return err
		}
	}
	if !list || !location {
		return FormatError("missing UUID list or URL")
	}
	return nil
}

// validateChannels 校验通道定义，检查颜色和透明度的关联关系
// 入参: info 图像信息
// 返回: error 错误信息
func validateChannels(info Info) error {
	if len(info.Channels) == 0 {
		return nil
	}
	if len(info.Channels) > 65535 {
		return FormatError("channel description count")
	}
	colors, opacity := make(map[uint16]bool), make(map[uint16]bool)
	for _, c := range info.Channels {
		if int(c.Index) >= channelCount(info) || (c.Type > ChannelPremultiplied && c.Type != ChannelUnspecified) {
			return FormatError("channel index or type")
		}
		if (c.Type == ChannelOpacity || c.Type == ChannelPremultiplied) && channelSpec(info, int(c.Index)).Signed {
			return FormatError("signed opacity channel")
		}
		if c.Association == 65535 || c.Type == ChannelUnspecified {
			continue
		}
		if c.Type == ChannelColor {
			if colors[c.Association] {
				return FormatError("duplicate color association")
			}
			colors[c.Association] = true
		} else {
			if opacity[c.Association] || opacity[0] || (c.Association == 0 && len(opacity) != 0) {
				return FormatError("conflicting opacity association")
			}
			opacity[c.Association] = true
		}
	}
	count := colorChannelCount(info)
	for i := 1; i <= count; i++ {
		if !colors[uint16(i)] {
			return FormatError("missing color association")
		}
	}
	return nil
}

// colorChannelCount 返回颜色空间所需的通道数
// 入参: info 图像信息
// 返回: int 通道数，颜色空间未知时返回零
func colorChannelCount(info Info) int {
	if len(info.ICCProfile) != 0 {
		if len(info.ICCProfile) >= 20 {
			switch string(info.ICCProfile[16:20]) {
			case "GRAY":
				return 1
			case "RGB ":
				return 3
			}
		}
		return 0
	}
	switch info.ColorSpace {
	case ColorGray:
		return 1
	case ColorSRGB, ColorSYCC:
		return 3
	}
	return 0
}

// validateColorChannels 检查颜色通道数量，枚举颜色空间仅接受无符号样本
// 入参: info 图像信息
// 返回: error 错误信息
func validateColorChannels(info Info) error {
	count := colorChannelCount(info)
	if count == 0 {
		return nil
	}
	if channelCount(info) < count {
		return FormatError("insufficient color channels")
	}
	indices := [3]int{0, 1, 2}
	for _, channel := range info.Channels {
		if channel.Type == ChannelColor && channel.Association >= 1 && int(channel.Association) <= count {
			indices[channel.Association-1] = int(channel.Index)
		}
	}
	for _, index := range indices[:count] {
		if len(info.ICCProfile) == 0 && channelSpec(info, index).Signed {
			return FormatError("enumerated color space requires unsigned channels")
		}
	}
	return nil
}

// validateMapping 校验调色板列及通道映射
// 入参: info 图像信息
// 返回: error 错误信息
func validateMapping(info Info) error {
	if (len(info.Palette) == 0) != (len(info.Mapping) == 0) || len(info.Palette) > 255 || len(info.Mapping) > 65536 {
		return FormatError("palette and component mapping")
	}
	for _, column := range info.Palette {
		if column.Precision == 0 || column.Precision > 38 || len(column.Values) == 0 || len(column.Values) > 1024 || len(column.Values) != len(info.Palette[0].Values) {
			return FormatError("palette precision or entry count")
		}
		lo, hi := sampleRange(ComponentInfo{Precision: column.Precision, Signed: column.Signed})
		for _, value := range column.Values {
			if value < lo || value > hi {
				return FormatError("palette sample range")
			}
		}
	}
	for _, mapping := range info.Mapping {
		if int(mapping.Component) >= len(info.Components) || mapping.Type > MappingPalette || (mapping.Type == MappingDirect && mapping.Column != 0) || (mapping.Type == MappingPalette && int(mapping.Column) >= len(info.Palette)) {
			return FormatError("component mapping fields")
		}
	}
	return nil
}

// channelSpec 返回映射后通道的精度、符号及网格
// 入参: info 图像信息, index 通道索引
// 返回: ComponentInfo 通道样本描述
func channelSpec(info Info, index int) ComponentInfo {
	if len(info.Mapping) == 0 {
		return info.Components[index]
	}
	m := info.Mapping[index]
	c := info.Components[m.Component]
	if m.Type == MappingPalette {
		column := info.Palette[m.Column]
		c.Precision, c.Signed = column.Precision, column.Signed
	}
	return c
}

// channelCount 返回逻辑通道数量
// 入参: info 图像信息
// 返回: int 通道数量
func channelCount(info Info) int {
	if len(info.Mapping) > 0 {
		return len(info.Mapping)
	}
	return len(info.Components)
}

// appendPaletteBoxes 写入调色板及对应通道映射
// 入参: header 容器头缓冲, info 图像信息
// 返回: []byte 容器头缓冲
func appendPaletteBoxes(header []byte, info Info) []byte {
	if len(info.Palette) == 0 {
		return header
	}
	entries := len(info.Palette[0].Values)
	data := binary.BigEndian.AppendUint16(nil, uint16(entries))
	data = append(data, byte(len(info.Palette)))
	for _, column := range info.Palette {
		data = append(data, encodedPrecision(ComponentInfo{Precision: column.Precision, Signed: column.Signed}))
	}
	for row := range entries {
		for _, column := range info.Palette {
			value := uint64(column.Values[row]) & (uint64(1)<<column.Precision - 1)
			for shift := (int(column.Precision+7)/8 - 1) * 8; shift >= 0; shift -= 8 {
				data = append(data, byte(value>>shift))
			}
		}
	}
	header = appendBox(header, "pclr", data)
	data = make([]byte, 0, len(info.Mapping)*4)
	for _, mapping := range info.Mapping {
		data = binary.BigEndian.AppendUint16(data, mapping.Component)
		data = append(data, byte(mapping.Type), mapping.Column)
	}
	return appendBox(header, "cmap", data)
}

// makeComponentLayout 按T.800附录B划分分辨率、区域、子带与码块，采用按分辨率连续分配消除碎片
// 入参: ctx 上下文, tile 瓦片的参考网格边界, component 分量信息, coding 编码参数, quant 量化参数, budget 分区内存预算
// 返回: componentLayout 瓦片分量分区, error 错误信息
func makeComponentLayout(ctx context.Context, tile image.Rectangle, component ComponentInfo, coding codingStyle, quant quantization, budget *layoutBudget) (componentLayout, error) {
	if tile.Empty() || tile.Min.X < 0 || tile.Min.Y < 0 || component.XStep == 0 || component.YStep == 0 || coding.levels < 0 || coding.levels > 32 || len(coding.precincts) != coding.levels+1 {
		return componentLayout{}, FormatError("tile-component layout")
	}
	if coding.blockSize.X < 4 || coding.blockSize.Y < 4 || coding.blockSize.X > 1024 || coding.blockSize.Y > 1024 || coding.blockSize.X*coding.blockSize.Y > 4096 || !powerOfTwo(coding.blockSize.X) || !powerOfTwo(coding.blockSize.Y) {
		return componentLayout{}, FormatError("code-block partition size")
	}
	if err := budget.add(uint64(coding.levels+1), 64); err != nil {
		return componentLayout{}, err
	}
	result := componentLayout{bounds: componentBounds(tile, component), coding: coding, resolutions: make([]resolutionLayout, coding.levels+1)}
	for level := range result.resolutions {
		if err := ctx.Err(); err != nil {
			return componentLayout{}, err
		}
		r := &result.resolutions[level]
		shift := coding.levels - level
		r.bounds = reduceBounds(result.bounds, shift)
		size := coding.precincts[level]
		if !powerOfTwo(size.X) || !powerOfTwo(size.Y) || size.X > 32768 || size.Y > 32768 || (level > 0 && (size.X < 2 || size.Y < 2)) {
			return componentLayout{}, FormatError("precinct partition size")
		}
		if r.bounds.Empty() {
			continue
		}
		grid := image.Rect(r.bounds.Min.X/size.X, r.bounds.Min.Y/size.Y, ceilDiv(r.bounds.Max.X, size.X), ceilDiv(r.bounds.Max.Y, size.Y))
		count, err := checkedProduct("precinct count", uint64(grid.Dx()), uint64(grid.Dy()), uint64(^uint(0)>>1))
		if err != nil {
			return componentLayout{}, err
		}
		if err := budget.add(count, 64); err != nil {
			return componentLayout{}, err
		}
		orientations := []bandOrientation{bandLL}
		bandSize := size
		if level > 0 {
			orientations = []bandOrientation{bandHL, bandLH, bandHH}
			bandSize = image.Pt(size.X/2, size.Y/2)
		}
		var bandBounds [3]image.Rectangle
		var bandMaxPlanes [3]int
		for i, orientation := range orientations {
			bandBounds[i] = subbandBounds(result.bounds, shift, orientation)
			index := 0
			if level > 0 {
				index = 3*(level-1) + int(orientation)
			}
			step, err := quant.step(index, coding.levels)
			if err != nil {
				return componentLayout{}, err
			}
			bandMaxPlanes[i] = quant.guard + step.exponent - 1
		}
		blockSize := image.Pt(min(coding.blockSize.X, bandSize.X), min(coding.blockSize.Y, bandSize.Y))
		totalBands, err := checkedProduct("band count", count, uint64(len(orientations)), uint64(^uint(0)>>1))
		if err != nil {
			return componentLayout{}, err
		}
		if err := budget.add(totalBands, 128); err != nil {
			return componentLayout{}, err
		}
		var totalBlocks, totalTrees, totalNodes uint64
		for py := grid.Min.Y; py < grid.Max.Y; py++ {
			y := max(int64(tile.Min.Y), int64(py)*int64(size.Y)*(int64(1)<<shift)*int64(component.YStep))
			if y > int64(^uint(0)>>1) {
				return componentLayout{}, FormatError("precinct reference coordinate")
			}
			for px := grid.Min.X; px < grid.Max.X; px++ {
				if err := ctx.Err(); err != nil {
					return componentLayout{}, err
				}
				x := max(int64(tile.Min.X), int64(px)*int64(size.X)*(int64(1)<<shift)*int64(component.XStep))
				if x > int64(^uint(0)>>1) {
					return componentLayout{}, FormatError("precinct reference coordinate")
				}
				for i := range orientations {
					area := intersectGridCell(bandBounds[i], px, py, bandSize)
					if area.Empty() {
						continue
					}
					bg := image.Rect(area.Min.X/blockSize.X, area.Min.Y/blockSize.Y, ceilDiv(area.Max.X, blockSize.X), ceilDiv(area.Max.Y, blockSize.Y))
					n := uint64(bg.Dx()) * uint64(bg.Dy())
					if err := budget.add(n, 144); err != nil {
						return componentLayout{}, err
					}
					nodes, err := tagTreeNodeCount(bg.Dx(), bg.Dy(), budget.limit/32)
					if err != nil {
						return componentLayout{}, err
					}
					if err := budget.add(uint64(nodes)*2+2, 32); err != nil {
						return componentLayout{}, err
					}
					totalBlocks += n
					totalTrees += 2
					totalNodes += uint64(nodes) * 2
				}
			}
		}
		r.precincts = make([]precinctLayout, int(count))
		bandsArena := make([]packetBand, int(totalBands))
		var blocksArena []packetBlock
		if totalBlocks > 0 {
			blocksArena = make([]packetBlock, int(totalBlocks))
		}
		var treesArena []tagTree
		if totalTrees > 0 {
			treesArena = make([]tagTree, int(totalTrees))
		}
		var nodesArena []tagNode
		if totalNodes > 0 {
			nodesArena = make([]tagNode, int(totalNodes))
		}
		bandOff, blockOff, treeOff, nodeOff := 0, 0, 0, 0
		for py := grid.Min.Y; py < grid.Max.Y; py++ {
			y := int(max(int64(tile.Min.Y), int64(py)*int64(size.Y)*(int64(1)<<shift)*int64(component.YStep)))
			for px := grid.Min.X; px < grid.Max.X; px++ {
				p := &r.precincts[(py-grid.Min.Y)*grid.Dx()+px-grid.Min.X]
				x := int(max(int64(tile.Min.X), int64(px)*int64(size.X)*(int64(1)<<shift)*int64(component.XStep)))
				p.position = image.Pt(x, y)
				p.bands = bandsArena[bandOff : bandOff+len(orientations)]
				bandOff += len(orientations)
				for i, orientation := range orientations {
					band := &p.bands[i]
					band.orientation = orientation
					band.bounds = bandBounds[i]
					band.maxPlanes = bandMaxPlanes[i]
					area := intersectGridCell(bandBounds[i], px, py, bandSize)
					if area.Empty() {
						continue
					}
					bg := image.Rect(area.Min.X/blockSize.X, area.Min.Y/blockSize.Y, ceilDiv(area.Max.X, blockSize.X), ceilDiv(area.Max.Y, blockSize.Y))
					n := bg.Dx() * bg.Dy()
					band.blocks = blocksArena[blockOff : blockOff+n]
					blockOff += n
					for by := bg.Min.Y; by < bg.Max.Y; by++ {
						for bx := bg.Min.X; bx < bg.Max.X; bx++ {
							block := &band.blocks[(by-bg.Min.Y)*bg.Dx()+bx-bg.Min.X]
							block.bounds = intersectGridCell(area, bx, by, blockSize)
							block.budget = budget
						}
					}
					nodes, _ := tagTreeNodeCount(bg.Dx(), bg.Dy(), budget.limit/32)
					inc := &treesArena[treeOff]
					zero := &treesArena[treeOff+1]
					treeOff += 2
					initTagTree(inc, nodesArena[nodeOff:nodeOff+nodes], bg.Dx(), bg.Dy())
					nodeOff += nodes
					initTagTree(zero, nodesArena[nodeOff:nodeOff+nodes], bg.Dx(), bg.Dy())
					nodeOff += nodes
					band.inclusion = inc
					band.zeroPlanes = zero
				}
			}
		}
	}
	return result, nil
}

// reduceBounds 将非负边界映射到指定低分辨率网格
// 入参: bounds 原始边界, shift 分辨率缩减级数
// 返回: image.Rectangle 缩减后的边界
func reduceBounds(bounds image.Rectangle, shift int) image.Rectangle {
	step := int64(1) << shift
	return image.Rect(int(ceilSigned(int64(bounds.Min.X), step)), int(ceilSigned(int64(bounds.Min.Y), step)),
		int(ceilSigned(int64(bounds.Max.X), step)), int(ceilSigned(int64(bounds.Max.Y), step)))
}

// subbandBounds 计算子带自身坐标系内的边界
// 入参: bounds 分量边界, shift 分辨率缩减级数, orientation 子带方向
// 返回: image.Rectangle 子带边界
func subbandBounds(bounds image.Rectangle, shift int, orientation bandOrientation) image.Rectangle {
	if orientation == bandLL {
		return reduceBounds(bounds, shift)
	}
	step := int64(1) << shift
	x, y := int64(orientation&1)*step, int64(orientation>>1)*step
	return image.Rect(int(ceilSigned(int64(bounds.Min.X)-x, step*2)), int(ceilSigned(int64(bounds.Min.Y)-y, step*2)),
		int(ceilSigned(int64(bounds.Max.X)-x, step*2)), int(ceilSigned(int64(bounds.Max.Y)-y, step*2)))
}

// intersectGridCell 使用64位坐标计算网格单元与图像区域的交集
// 入参: bounds 图像区域, x 网格列, y 网格行, size 单元尺寸
// 返回: image.Rectangle 交集边界
func intersectGridCell(bounds image.Rectangle, x, y int, size image.Point) image.Rectangle {
	x0, y0 := max(int64(bounds.Min.X), int64(x)*int64(size.X)), max(int64(bounds.Min.Y), int64(y)*int64(size.Y))
	x1, y1 := min(int64(bounds.Max.X), (int64(x)+1)*int64(size.X)), min(int64(bounds.Max.Y), (int64(y)+1)*int64(size.Y))
	if x0 >= x1 || y0 >= y1 {
		return image.Rectangle{}
	}
	return image.Rect(int(x0), int(y0), int(x1), int(y1))
}

// ceilSigned 计算有符号整数除法的向上取整值，除数须为正数
// 入参: value 被除数, divisor 正除数
// 返回: int64 向上取整后的商
func ceilSigned(value, divisor int64) int64 {
	q := value / divisor
	if value%divisor > 0 {
		q++
	}
	return q
}

// powerOfTwo 判断正整数是否为二的幂
// 入参: n 数值
// 返回: bool 是否为二的幂
func powerOfTwo(n int) bool { return n > 0 && n&(n-1) == 0 }

// validateResolution 检查水平和垂直分辨率，两者须同时为零或均为有限正数
// 入参: resolution 分辨率
// 返回: error 错误信息
func validateResolution(resolution Resolution) error {
	if resolution == (Resolution{}) {
		return nil
	}
	if !(resolution.X > 0) || !(resolution.Y > 0) || math.IsInf(resolution.X, 0) || math.IsInf(resolution.Y, 0) {
		return FormatError("invalid grid resolution")
	}
	return nil
}

// reduceResolution 按缩减级数调整物理分辨率，不修改原始信息
// 入参: info 图像信息, reduce 分辨率缩减级数
// 返回: Info 缩减后的图像信息
func reduceResolution(info Info, reduce int) Info {
	info.CaptureResolution.X = math.Ldexp(info.CaptureResolution.X, -reduce)
	info.CaptureResolution.Y = math.Ldexp(info.CaptureResolution.Y, -reduce)
	info.DisplayResolution.X = math.Ldexp(info.DisplayResolution.X, -reduce)
	info.DisplayResolution.Y = math.Ldexp(info.DisplayResolution.Y, -reduce)
	return info
}

// appendResolutionBox 写入已指定的物理分辨率
// 入参: target 容器头缓冲, info 图像信息
// 返回: []byte 容器头缓冲, error 错误信息
func appendResolutionBox(target []byte, info Info) ([]byte, error) {
	var fields [36]byte
	data := fields[:0]
	for i, resolution := range []Resolution{info.CaptureResolution, info.DisplayResolution} {
		if resolution == (Resolution{}) {
			continue
		}
		hn, hd, he, err := encodeResolution(resolution.X)
		if err != nil {
			return nil, err
		}
		vn, vd, ve, err := encodeResolution(resolution.Y)
		if err != nil {
			return nil, err
		}
		var value [10]byte
		binary.BigEndian.PutUint16(value[:2], vn)
		binary.BigEndian.PutUint16(value[2:4], vd)
		binary.BigEndian.PutUint16(value[4:6], hn)
		binary.BigEndian.PutUint16(value[6:8], hd)
		value[8], value[9] = byte(ve), byte(he)
		kind := "resc"
		if i == 1 {
			kind = "resd"
		}
		data = appendBox(data, kind, value[:])
	}
	if len(data) > 0 {
		target = appendBox(target, "res ", data)
	}
	return target, nil
}

// encodeResolution 将分辨率编码为16位分子、分母及有符号十进制指数
// 入参: value 每米参考网格点数
// 返回: uint16 分子, uint16 分母, int8 指数, error 错误信息
func encodeResolution(value float64) (uint16, uint16, int8, error) {
	if !(value >= math.Pow10(-128)/65535) || value > 65535*math.Pow10(127) {
		return 0, 0, 0, FormatError("grid resolution exceeds JP2 range")
	}
	var numerator, denominator uint16
	var exponent int8
	best := math.Inf(1)
	for e := -128; e <= 127; e++ {
		scale := math.Pow10(e)
		ratio := value / scale
		if ratio < 1.0/65535 || ratio > 65535 {
			continue
		}
		n, d := resolutionFraction(ratio)
		delta := math.Abs(float64(n)/float64(d)*scale - value)
		if delta < best {
			numerator, denominator, exponent, best = n, d, int8(e), delta
			if delta == 0 {
				break
			}
		}
	}
	if denominator == 0 {
		return 0, 0, 0, FormatError("unrepresentable grid resolution")
	}
	return numerator, denominator, exponent, nil
}

// resolutionFraction 在分子和分母的取值范围内，用连分数逼近给定正数
// 入参: value 目标比值
// 返回: uint16 分子, uint16 分母
func resolutionFraction(value float64) (uint16, uint16) {
	p0, q0, p1, q1 := uint64(0), uint64(1), uint64(1), uint64(0)
	x := value
	for {
		limit := uint64(65535)
		if p1 != 0 {
			limit = min(limit, (65535-p0)/p1)
		}
		if q1 != 0 {
			limit = min(limit, (65535-q0)/q1)
		}
		a := math.Floor(x)
		if a > float64(limit) {
			p, q := p0+limit*p1, q0+limit*q1
			if q != 0 && p != 0 && (q1 == 0 || p1 == 0 || math.Abs(float64(p)/float64(q)-value) < math.Abs(float64(p1)/float64(q1)-value)) {
				return uint16(p), uint16(q)
			}
			return uint16(p1), uint16(q1)
		}
		p0, q0, p1, q1 = p1, q1, p0+uint64(a)*p1, q0+uint64(a)*q1
		if x == a {
			return uint16(p1), uint16(q1)
		}
		x = 1 / (x - a)
	}
}

// Metadata 按文件顺序读取JP2顶层的XML、UUID、UUID信息和版权元数据
// 返回数据由调用方独立持有，不影响图像解码，也不会在重新编码时自动写入
// 裸码流返回空列表；未知框不返回，外部URL不会被访问
// 入参: ctx 上下文
// 返回: []MetadataBox 元数据框, error 错误信息
func (d *Decoder) Metadata(ctx context.Context) ([]MetadataBox, error) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.closed || d.decoderMeta == nil || d.index == nil || d.source == nil {
		return nil, fmt.Errorf("decoder is closed")
	}
	limits, err := d.decodeLimits(d.options.Limits)
	if err != nil {
		return nil, err
	}
	cache := d.tileCacheMemory()
	if cache >= limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "metadata memory", Limit: limits.MaxMemoryBytes, Required: cache + 1}
	}
	limits.MaxMemoryBytes -= cache
	var signature [2]byte
	if _, err := d.source.readAt(ctx, signature[:], 0); err != nil {
		return nil, err
	}
	if signature == [2]byte{0xff, 0x4f} {
		return nil, nil
	}
	reader := io.NewSectionReader(contextReaderAt{ctx: ctx, source: d.source}, 0, d.source.size)
	h := headerReader{ctx: ctx, r: reader, limits: limits, read: 12}
	if _, err := reader.Seek(12, io.SeekStart); err != nil {
		return nil, err
	}
	budget := layoutBudget{limit: limits.MaxMemoryBytes}
	var result []MetadataBox
	for h.read < uint64(d.source.size) {
		kind, end, err := h.box(uint64(d.source.size))
		if err != nil {
			return nil, err
		}
		if metadataType(kind) {
			length := end - h.read
			if _, err := checkedProduct("metadata size", length, 1, uint64(^uint(0)>>1)); err != nil {
				return nil, err
			}
			if err := budget.add(1, length); err != nil {
				return nil, err
			}
			box := MetadataBox{Type: kind, Data: make([]byte, int(length))}
			if err := h.full(box.Data); err != nil {
				return nil, err
			}
			if err := validateMetadataBox(ctx, box); err != nil {
				return nil, err
			}
			result, err = appendBudgeted(result, box, &budget, 48)
			if err != nil {
				return nil, err
			}
		}
		if _, err := reader.Seek(int64(end), io.SeekStart); err != nil {
			return nil, err
		}
		h.read = end
	}
	return result, ctx.Err()
}

// setMetadata 校验并复制显式指定的元数据，将副本计入编码内存预算
// 入参: ctx 上下文, boxes 元数据框
// 返回: error 错误信息
func (p *encodingPlan) setMetadata(ctx context.Context, boxes []MetadataBox) error {
	if len(boxes) == 0 {
		return nil
	}
	if p.format != FormatJP2 {
		return fmt.Errorf("metadata requires JP2 output")
	}
	budget := layoutBudget{limit: p.limits.MaxMemoryBytes}
	if err := budget.add(uint64(len(boxes)), 48); err != nil {
		return err
	}
	for _, box := range boxes {
		if err := validateMetadataBox(ctx, box); err != nil {
			return err
		}
		if err := budget.add(uint64(len(box.Data)), 1); err != nil {
			return err
		}
	}
	if budget.used >= p.limits.MaxMemoryBytes {
		return &LimitError{Resource: "metadata memory", Limit: p.limits.MaxMemoryBytes, Required: budget.used + 1}
	}
	p.metadata = make([]MetadataBox, len(boxes))
	for i, box := range boxes {
		data, err := cloneSliceContext(ctx, box.Data)
		if err != nil {
			return err
		}
		p.metadata[i] = MetadataBox{Type: box.Type, Data: data}
	}
	p.limits.MaxMemoryBytes -= budget.used
	return nil
}

// metadataBox 写入元数据框，必要时使用64位扩展长度
// 入参: box 元数据框
// 返回: error 错误信息
func (w *codestreamWriter) metadataBox(box MetadataBox) error {
	var header [16]byte
	copy(header[4:8], box.Type)
	length := uint64(len(box.Data)) + 8
	size := 8
	if length > uint64(^uint32(0)) {
		binary.BigEndian.PutUint32(header[:4], 1)
		binary.BigEndian.PutUint64(header[8:], length+8)
		size = 16
	} else {
		binary.BigEndian.PutUint32(header[:4], uint32(length))
	}
	if err := w.write(header[:size]); err != nil {
		return err
	}
	for data := box.Data; len(data) > 0; {
		n := min(len(data), 32768)
		if err := w.write(data[:n]); err != nil {
			return err
		}
		data = data[n:]
	}
	return w.ctx.Err()
}

// channelBox 读取JP2通道定义
// 入参: header JP2头部信息, length 内容字节数
// 返回: error 错误信息
func (h *headerReader) channelBox(header *jp2Header, length uint64) error {
	if header.channels != nil || length < 2 {
		return FormatError("channel definition box")
	}
	var data [6]byte
	if err := h.full(data[:2]); err != nil {
		return err
	}
	count := int(binary.BigEndian.Uint16(data[:2]))
	if count == 0 || uint64(count)*6+2 != length {
		return FormatError("channel definition length")
	}
	if err := h.reserve(uint64(count), 8); err != nil {
		return err
	}
	header.channels = make([]ChannelInfo, count)
	for i := range header.channels {
		if err := h.full(data[:]); err != nil {
			return err
		}
		header.channels[i] = ChannelInfo{Index: binary.BigEndian.Uint16(data[:2]), Type: ChannelType(binary.BigEndian.Uint16(data[2:4])), Association: binary.BigEndian.Uint16(data[4:6])}
	}
	return nil
}

// paletteBox 读取调色板并检查各列精度与填充位
// 入参: header JP2头部信息, length 内容字节数
// 返回: error 错误信息
func (h *headerReader) paletteBox(header *jp2Header, length uint64) error {
	if header.palette != nil || length < 3 {
		return FormatError("palette box")
	}
	var fixed [3]byte
	if err := h.full(fixed[:]); err != nil {
		return err
	}
	entries, columns := int(binary.BigEndian.Uint16(fixed[:2])), int(fixed[2])
	if entries < 1 || entries > 1024 || columns < 1 || length < uint64(3+columns) {
		return FormatError("palette dimensions")
	}
	if err := h.reserve(uint64(columns), uint64(33+8*entries)); err != nil {
		return err
	}
	depths := make([]byte, columns)
	if err := h.full(depths); err != nil {
		return err
	}
	stride := 0
	for _, depth := range depths {
		precision := (depth & 127) + 1
		if precision > 38 {
			return FormatError("palette precision")
		}
		stride += int(precision+7) / 8
	}
	if length != uint64(3+columns+stride*entries) {
		return FormatError("palette length")
	}
	header.palette = make([]PaletteColumn, columns)
	for i, depth := range depths {
		header.palette[i] = PaletteColumn{Precision: (depth & 127) + 1, Signed: depth&128 != 0, Values: make([]int64, entries)}
	}
	var data [5]byte
	for row := range entries {
		for _, column := range header.palette {
			n := int(column.Precision+7) / 8
			if err := h.full(data[:n]); err != nil {
				return err
			}
			var value uint64
			for _, b := range data[:n] {
				value = value<<8 | uint64(b)
			}
			if value>>column.Precision != 0 {
				return FormatError("palette padding bits")
			}
			v := int64(value)
			if column.Signed {
				shift := 64 - column.Precision
				v = v << shift >> shift
			}
			column.Values[row] = v
		}
	}
	return nil
}

// mappingBox 读取通道映射，待JP2头部读取完成后校验分量和调色板引用
// 入参: header JP2头部信息, length 内容字节数
// 返回: error 错误信息
func (h *headerReader) mappingBox(header *jp2Header, length uint64) error {
	if header.mapping != nil || length == 0 || length%4 != 0 || length/4 > 65536 {
		return FormatError("component mapping box")
	}
	if err := h.reserve(length/4, 8); err != nil {
		return err
	}
	header.mapping = make([]ChannelMapping, int(length/4))
	var data [4]byte
	for i := range header.mapping {
		if err := h.full(data[:]); err != nil {
			return err
		}
		header.mapping[i] = ChannelMapping{Component: binary.BigEndian.Uint16(data[:2]), Type: MappingType(data[2]), Column: data[3]}
	}
	return nil
}

// add 检查新增分配并更新内存用量
// 入参: count 数量, size 单项字节数
// 返回: error 错误信息
func (b *layoutBudget) add(count, size uint64) error {
	n, err := checkedProduct("layout memory", count, size, b.limit)
	if err != nil {
		return err
	}
	used, err := checkTotal("layout memory", b.used, n, b.limit)
	if err == nil {
		b.used = used
	}
	return err
}

// resolutionBox 读取并校验采集分辨率和显示分辨率
// 入参: header JP2头部信息, end 分辨率框末尾的字节偏移
// 返回: error 错误信息
func (h *headerReader) resolutionBox(header *jp2Header, end uint64) error {
	if header.hasResolution {
		return FormatError("duplicate resolution box")
	}
	header.hasResolution = true
	for h.read < end {
		kind, childEnd, err := h.box(end)
		if err != nil {
			return err
		}
		if kind != "resc" && kind != "resd" {
			if err := h.skip(childEnd - h.read); err != nil {
				return err
			}
			continue
		}
		target := &header.capture
		if kind == "resd" {
			target = &header.display
		}
		if *target != (Resolution{}) || childEnd-h.read != 10 {
			return FormatError("resolution field length or duplicate")
		}
		var data [10]byte
		if err := h.full(data[:]); err != nil {
			return err
		}
		vn, vd := binary.BigEndian.Uint16(data[:2]), binary.BigEndian.Uint16(data[2:4])
		hn, hd := binary.BigEndian.Uint16(data[4:6]), binary.BigEndian.Uint16(data[6:8])
		if vn == 0 || vd == 0 || hn == 0 || hd == 0 {
			return FormatError("zero resolution numerator or denominator")
		}
		target.X = float64(hn) / float64(hd) * math.Pow10(int(int8(data[9])))
		target.Y = float64(vn) / float64(vd) * math.Pow10(int(int8(data[8])))
	}
	if header.capture == (Resolution{}) && header.display == (Resolution{}) {
		return FormatError("missing capture or display resolution")
	}
	return nil
}
