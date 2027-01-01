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
)

// componentHeaderMemory 读取头部时为每个分量及其SIZ字段预留的字节数
const componentHeaderMemory uint64 = 32

// JPEG2000码流标记值
const (
	markerSOC = 0xff4f
	markerCAP = 0xff50
	markerSIZ = 0xff51
	markerCOD = 0xff52
	markerCOC = 0xff53
	markerTLM = 0xff55
	markerPRF = 0xff56
	markerPLM = 0xff57
	markerPLT = 0xff58
	markerQCD = 0xff5c
	markerQCC = 0xff5d
	markerRGN = 0xff5e
	markerPOC = 0xff5f
	markerPPM = 0xff60
	markerPPT = 0xff61
	markerCRG = 0xff63
	markerCOM = 0xff64
	markerSOT = 0xff90
	markerSOP = 0xff91
	markerEPH = 0xff92
	markerSOD = 0xff93
	markerEOC = 0xffd9
)

// streamIndex 保存主头参数及瓦片分段索引
type streamIndex struct {
	info          Info
	main          codingHeader
	tileOrigin    image.Point
	tileSize      [2]uint32
	columns       int
	rows          int
	tiles         []tileIndex
	parts         []*tilePart
	memory        uint64
	minLevels     int
	registration  bool
	tileLengths   map[byte][]tileLength
	packetLengths packetLengthTable
}

// tileIndex 保存瓦片专用编码参数及按序排列的分段
type tileIndex struct {
	header  codingHeader
	parts   []*tilePart
	total   int
	volumes []progressionVolume
}

// tilePart 记录瓦片分段的数据位置、集中包头和渐进顺序变更
type tilePart struct {
	start        int64
	tile         uint16
	data         inputRange
	packed       map[byte]inputRange
	headers      []inputRange
	progressions []progressionVolume
	lengths      packetLengthTable
	plm, plt     []inputRange
}

// tileParameters 保存继承主头参数后的瓦片配置
type tileParameters struct {
	defaults defaultCoding
	styles   []codingStyle
	quant    []quantization
	roi      []uint8
	volumes  []progressionVolume
}

// headerReader 在资源限制内读取图像头部，不关闭输入流
type headerReader struct {
	ctx        context.Context
	r          io.Reader
	data       []byte
	limits     Limits
	read       uint64
	memory     uint64
	configOnly bool
}

// jp2Header 保存JP2图像头及颜色信息
type jp2Header struct {
	width            uint32
	height           uint32
	components       uint16
	precision        byte
	bits             []byte
	channels         []ChannelInfo
	mapping          []ChannelMapping
	palette          []PaletteColumn
	color            ColorSpace
	icc              []byte
	hasColor         bool
	colorPrec        int8
	colorApprox      byte
	fallbackColor    ColorSpace
	hasFallbackColor bool
	fallbackPrec     int8
	fallbackApprox   byte
	colorErr         error
	capture          Resolution
	display          Resolution
	hasResolution    bool
}

// markerReader 在给定码流范围内读取标记段
type markerReader struct {
	source   *inputSource
	position int64
	end      int64
	limits   Limits
}

// markerSegment 保存标记类型、起点及参数
type markerSegment struct {
	code   uint16
	offset int64
	data   []byte
}

// defaultCoding 保存COD规定的默认编码参数
type defaultCoding struct {
	component codingStyle
	order     Progression
	layers    int
	mct       bool
	sop, eph  bool
}

// codingHeader 保存当前头部明确声明的参数，不提前应用继承规则
type codingHeader struct {
	defaults     *defaultCoding
	coding       map[int]codingStyle
	quantization *quantization
	quant        map[int]quantization
	roi          map[int]uint8
	progressions []progressionVolume
	packed       map[byte]inputRange
}

// codingStyle 保存分量的小波分解、码块编码及区域划分参数
type codingStyle struct {
	levels     int
	blockSize  image.Point
	style      CodeBlockStyle
	reversible bool
	precincts  []image.Point
}

// quantization 保存量化方式、保护位数及各子带的步长参数
type quantization struct {
	kind  uint8
	guard int
	steps []quantStep
}

// quantStep 保存量化步长的指数与尾数
type quantStep struct {
	exponent int
	mantissa uint16
}

// tileLength 保存TLM瓦片编号及分段长度，内部以65535表示省略编号
type tileLength struct {
	length uint32
	tile   uint16
}

// DecodeConfig 读取图像尺寸与显示颜色模型，不解码图像样本
// 入参: r 输入流
// 返回: image.Config 图像配置, error 错误信息
func DecodeConfig(r io.Reader) (image.Config, error) {
	return DecodeConfigContext(context.Background(), r, nil)
}

// DecodeConfigContext 读取显示尺寸及颜色模型，不解码样本或建立整幅图像索引
// 仅读取头部，成功不代表完整码流有效；MaxLayers、Workers和Warning不参与配置读取
// 入参: ctx 上下文, r 输入流, opts 解码选项
// 返回: image.Config 图像配置, error 错误信息
func DecodeConfigContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Config, error) {
	options, err := decodeOptions(opts)
	if err != nil {
		return image.Config{}, err
	}
	info, err := readHeader(ctx, r, options.Limits, true)
	if err != nil {
		return image.Config{}, err
	}
	info, err = decodingColor(info, options.ColorSpace)
	if err != nil {
		return image.Config{}, err
	}
	info.Bounds = reduceBounds(info.Bounds, options.Reduce)
	plan, err := makeDisplayPlanConfig(ctx, info)
	if err != nil {
		return image.Config{}, err
	}
	return image.Config{Width: plan.grid.Dx(), Height: plan.grid.Dy(), ColorModel: plan.model}, nil
}

// parseSIZPayload 解析SIZ标记段载荷，校验图像和瓦片网格并返回图像信息及瓦片网格参数
// 入参: data SIZ标记参数数据（不含标记与长度字段）, limits 资源限制
// 返回: Info 图像信息, uint16 能力标志Rsiz, [2]uint32 瓦片尺寸, image.Point 瓦片起点, error 错误信息
func parseSIZPayload(data []byte, limits Limits) (Info, uint16, [2]uint32, image.Point, error) {
	if len(data) < 36 {
		return Info{}, 0, [2]uint32{}, image.Point{}, FormatError("SIZ length or component count")
	}
	count := int(binary.BigEndian.Uint16(data[34:36]))
	if count < 1 || count > 16384 || len(data) != 36+3*count {
		return Info{}, 0, [2]uint32{}, image.Point{}, FormatError("SIZ length or component count")
	}
	var grid [8]uint64
	for i := range grid {
		grid[i] = uint64(binary.BigEndian.Uint32(data[2+i*4 : 6+i*4]))
	}
	x, y, x0, y0 := grid[0], grid[1], grid[2], grid[3]
	tw, th, tx, ty := grid[4], grid[5], grid[6], grid[7]
	if x <= x0 || y <= y0 || tw == 0 || th == 0 || tx > x0 || ty > y0 || tx+tw <= x0 || ty+th <= y0 {
		return Info{}, 0, [2]uint32{}, image.Point{}, FormatError("reference or tile grid")
	}
	if _, err := checkedProduct("tiles", (x-tx+tw-1)/tw, (y-ty+th-1)/th, 65535); err != nil {
		return Info{}, 0, [2]uint32{}, image.Point{}, err
	}
	maxInt := uint64(^uint(0) >> 1)
	if x > maxInt || y > maxInt {
		return Info{}, 0, [2]uint32{}, image.Point{}, &LimitError{Resource: "coordinates", Limit: maxInt, Required: max(x, y)}
	}
	if _, err := checkedProduct("header memory", uint64(count), componentHeaderMemory, limits.MaxMemoryBytes); err != nil {
		return Info{}, 0, [2]uint32{}, image.Point{}, err
	}
	compData := data[36:]
	info := Info{Bounds: image.Rect(int(x0), int(y0), int(x), int(y)), Components: make([]ComponentInfo, count)}
	for i := range info.Components {
		info.Components[i] = ComponentInfo{
			Precision: (compData[3*i] & 0x7f) + 1,
			Signed:    compData[3*i]&0x80 != 0,
			XStep:     compData[3*i+1],
			YStep:     compData[3*i+2],
		}
	}
	if err := validateInfo(info); err != nil {
		return Info{}, 0, [2]uint32{}, image.Point{}, err
	}
	rsiz := binary.BigEndian.Uint16(data[:2])
	tileSize := [2]uint32{uint32(tw), uint32(th)}
	tileOrigin := image.Pt(int(tx), int(ty))
	return info, rsiz, tileSize, tileOrigin, nil
}

// readCodestreamMainHeader 单遍扫描码流主头直至首个SOT标记，消除主头二次扫描
// 入参: ctx 上下文, reader 标记读取器, limits 资源限制
// 返回: *streamIndex 已解析主头状态的索引, markerSegment 首个SOT标记, layoutBudget 剩余元数据预算, error 错误信息
func readCodestreamMainHeader(ctx context.Context, reader *markerReader, limits Limits) (*streamIndex, markerSegment, layoutBudget, error) {
	marker, err := reader.next(ctx)
	if err != nil {
		return nil, markerSegment{}, layoutBudget{}, err
	}
	if marker.code != markerSOC {
		return nil, markerSegment{}, layoutBudget{}, FormatError("missing SOC")
	}
	marker, err = reader.next(ctx)
	if err != nil {
		return nil, markerSegment{}, layoutBudget{}, err
	}
	if marker.code != markerSIZ {
		return nil, markerSegment{}, layoutBudget{}, FormatError("SIZ must follow SOC")
	}
	info, rsiz, tileSize, tileOrigin, err := parseSIZPayload(marker.data, limits)
	if err != nil {
		return nil, markerSegment{}, layoutBudget{}, err
	}
	capabilities := capabilityHeader{rsiz: rsiz}
	if capabilities.rsiz&0xb000 != 0 {
		return nil, markerSegment{}, layoutBudget{}, UnsupportedError("JPEG2000 Part 2 or reserved capabilities")
	}
	result := &streamIndex{
		info:       info,
		minLevels:  32,
		tileSize:   tileSize,
		tileOrigin: tileOrigin,
		columns:    int(ceilSigned(int64(info.Bounds.Max.X-tileOrigin.X), int64(tileSize[0]))),
		rows:       int(ceilSigned(int64(info.Bounds.Max.Y-tileOrigin.Y), int64(tileSize[1]))),
	}
	budget := layoutBudget{limit: limits.MaxMemoryBytes}
	if err := budget.add(uint64(result.columns*result.rows), 192); err != nil {
		return nil, markerSegment{}, layoutBudget{}, err
	}
	if err := budget.add(uint64(len(info.Components)), componentHeaderMemory); err != nil {
		return nil, markerSegment{}, layoutBudget{}, err
	}
	result.tiles = make([]tileIndex, result.columns*result.rows)
	for {
		marker, err = reader.next(ctx)
		if err != nil {
			return nil, markerSegment{}, layoutBudget{}, err
		}
		if marker.code == markerSOT {
			break
		}
		if handled, err := capabilities.parse(marker); err != nil {
			return nil, markerSegment{}, layoutBudget{}, err
		} else if handled {
			continue
		}
		if err := result.readMainMarker(marker, &budget); err != nil {
			return nil, markerSegment{}, layoutBudget{}, err
		}
	}
	if err := capabilities.complete(); err != nil {
		return nil, markerSegment{}, layoutBudget{}, err
	}
	if result.main.defaults == nil || result.main.quantization == nil {
		return nil, markerSegment{}, layoutBudget{}, FormatError("missing COD or QCD")
	}
	return result, marker, budget, nil
}

// readCodestream 建立码流索引，不读取码字数据
// 入参: ctx 上下文, source 输入源, extent 码流范围, limits 资源限制, warning 分段声明恢复回调，nil时严格校验
// 返回: *streamIndex 码流索引, error 错误信息
func readCodestream(ctx context.Context, source *inputSource, extent inputRange, limits Limits, warning func(error)) (*streamIndex, error) {
	limits = limits.normalized()
	if extent.offset < 0 || extent.length < 2 || extent.offset > source.size || extent.length > source.size-extent.offset {
		return nil, FormatError("codestream extent")
	}
	if uint64(extent.length) > limits.MaxInputBytes {
		return nil, &LimitError{Resource: "input", Limit: limits.MaxInputBytes, Required: uint64(extent.length)}
	}
	reader := markerReader{source: source, position: extent.offset, end: extent.offset + extent.length, limits: limits}
	result, marker, budget, err := readCodestreamMainHeader(ctx, &reader, limits)
	if err != nil {
		return nil, err
	}
	info := result.info
	for marker.code == markerSOT {
		if err := result.readTilePart(ctx, &reader, marker, &budget, warning != nil); err != nil {
			return nil, err
		}
		marker, err = reader.next(ctx)
		if err != nil {
			return nil, err
		}
	}
	if marker.code != markerEOC || reader.position != reader.end {
		return nil, FormatError("missing or misplaced EOC")
	}
	tileLengthError := result.validateTileLengths(ctx, &budget)
	if tileLengthError != nil {
		if _, invalid := tileLengthError.(FormatError); warning == nil || !invalid {
			return nil, tileLengthError
		}
		result.releaseTileLengths(&budget)
	}
	parameterMemory := uint64(len(info.Components))*128 + 48
	if err := budget.add(1, parameterMemory); err != nil {
		return nil, err
	}
	reversible := true
	for i := range result.tiles {
		tile := &result.tiles[i]
		if len(tile.parts) == 0 || tile.total > len(tile.parts) || (warning == nil && tile.total != 0 && tile.total != len(tile.parts)) {
			return nil, FormatError("missing tile or tile-part")
		}
		if err := tile.indexProgressions(&budget); err != nil {
			return nil, err
		}
		params, err := result.parameters(i)
		if err != nil {
			return nil, err
		}
		for c, style := range params.styles {
			result.minLevels = min(result.minLevels, style.levels)
			if !style.reversible || params.quant[c].kind != uint8(QuantizationNone) {
				reversible = false
			}
		}
	}
	result.info.Reversible = reversible
	budget.used -= parameterMemory
	if err := result.indexPackedHeaders(ctx, source, &budget); err != nil {
		return nil, err
	}
	if err := result.indexPacketLengths(ctx, source, &budget); err != nil {
		return nil, err
	}
	result.memory = budget.used
	if warning != nil {
		if tileLengthError != nil {
			warning(fmt.Errorf("%w; inconsistent TLM index ignored, validated SOT tile-parts used", tileLengthError))
		}
		for i := range result.tiles {
			tile := &result.tiles[i]
			if tile.total != 0 && tile.total < len(tile.parts) {
				warning(FormatError(fmt.Sprintf("tile %d declares %d tile-parts; recovered %d sequential tile-parts", i, tile.total, len(tile.parts))))
			}
		}
	}
	return result, nil
}

// colorBoxBetter 比较候选colr盒是否优于当前已选中的colr盒
// 入参: prec 候选有符号优先级, approx 候选近似度, curPrec 当前优先级, curApprox 当前近似度
// 返回: bool 是否优先选用候选盒
func colorBoxBetter(prec int8, approx byte, curPrec int8, curApprox byte) bool {
	if prec != curPrec {
		return prec > curPrec
	}
	return approx != 0 && curApprox != 0 && approx < curApprox
}

// readHeader 识别J2K码流或JP2容器并检查图像尺寸，支持*bytes.Reader与*bytes.Buffer零拷贝及轻量ICC配置模式
// 入参: ctx 上下文, r 输入流, limits 资源限制, configOnly 是否仅解析配置所需的轻量ICC色彩空间签名
// 返回: Info 图像信息, error 错误信息
func readHeader(ctx context.Context, r io.Reader, limits Limits, configOnly bool) (Info, error) {
	if r == nil {
		return Info{}, fmt.Errorf("nil reader")
	}
	h := &headerReader{ctx: ctx, r: r, limits: limits.normalized(), configOnly: configOnly}
	switch src := r.(type) {
	case *bytes.Reader:
		if src == nil {
			return Info{}, fmt.Errorf("nil reader")
		}
		if view, ok := borrowBytesReader(src); ok {
			h.data = view
		}
	case *bytes.Buffer:
		if src == nil {
			return Info{}, fmt.Errorf("nil reader")
		}
		b := src.Bytes()
		if len(b) == 0 {
			h.data = emptyBytes
		} else {
			h.data = b[:len(b):len(b)]
		}
	}
	var prefix [2]byte
	if err := h.full(prefix[:]); err != nil {
		return Info{}, err
	}
	if prefix == [2]byte{0xff, 0x4f} {
		return h.siz()
	}
	var signature [12]byte
	copy(signature[:], prefix[:])
	if err := h.full(signature[2:]); err != nil {
		return Info{}, err
	}
	if string(signature[:]) != "\x00\x00\x00\x0cjP  \r\n\x87\n" {
		return Info{}, FormatError("signature")
	}
	return h.jp2()
}

// markerComponent 读取分量索引，字段宽度由分量总数决定
// 入参: data 标记参数, count 分量总数
// 返回: int 分量索引, []byte 剩余参数, error 错误信息
func markerComponent(data []byte, count int) (int, []byte, error) {
	width := 1
	if count >= 257 {
		width = 2
	}
	if count < 1 || count > 16384 || len(data) < width {
		return 0, nil, FormatError("component marker length")
	}
	index := int(data[0])
	if width == 2 {
		index = int(binary.BigEndian.Uint16(data))
	}
	if index >= count {
		return 0, nil, FormatError("component marker index")
	}
	return index, data[width:], nil
}

// readProgressions 解析POC中的渐进范围
// 入参: data 标记参数, count 分量总数
// 返回: []progressionVolume 渐进范围, error 错误信息
func readProgressions(data []byte, count int) ([]progressionVolume, error) {
	width := 1
	if count >= 257 {
		width = 2
	}
	size := 5 + 2*width
	if len(data) == 0 || len(data)%size != 0 {
		return nil, FormatError("POC length")
	}
	result := make([]progressionVolume, len(data)/size)
	for i := range result {
		p := data[i*size:]
		componentStart, componentEnd := int(p[1]), int(p[width+4])
		if width == 2 {
			componentStart, componentEnd = int(binary.BigEndian.Uint16(p[1:])), int(binary.BigEndian.Uint16(p[width+4:]))
		}
		if width == 1 && componentEnd == 0 {
			componentEnd = 256
		}
		v := progressionVolume{componentStart: componentStart, componentEnd: componentEnd, resolutionStart: int(p[0]), resolutionEnd: int(p[width+3]), layerEnd: int(binary.BigEndian.Uint16(p[width+1:])), order: Progression(p[size-1])}
		if v.componentStart >= v.componentEnd || v.componentEnd > 16384 || v.resolutionStart >= v.resolutionEnd || v.resolutionEnd > 33 || v.layerEnd == 0 || v.order > CPRL {
			return nil, FormatError("POC bounds")
		}
		result[i] = v
	}
	return result, nil
}

// readCodingStyle 读取COD或COC中的分量编码参数
// 入参: data 参数数据, precincts 是否包含区域尺寸
// 返回: codingStyle 分量编码参数, error 错误信息
func readCodingStyle(data []byte, precincts bool) (codingStyle, error) {
	if len(data) < 5 {
		return codingStyle{}, FormatError("coding style length")
	}
	levels := int(data[0])
	length := 5
	if precincts {
		length += levels + 1
	}
	if levels > 32 || len(data) != length || data[1] > 8 || data[2] > 8 || int(data[1])+int(data[2]) > 8 || data[3]&^63 != 0 || data[4] > 1 {
		return codingStyle{}, FormatError("coding style fields")
	}
	result := codingStyle{levels: levels, blockSize: image.Pt(1<<(data[1]+2), 1<<(data[2]+2)),
		style: CodeBlockStyle(data[3]), reversible: data[4] == 1, precincts: make([]image.Point, levels+1)}
	for i := range result.precincts {
		x, y := uint8(15), uint8(15)
		if precincts {
			x, y = data[5+i]&15, data[5+i]>>4
		}
		if i > 0 && (x == 0 || y == 0) {
			return codingStyle{}, FormatError("precinct size at nonzero resolution")
		}
		result.precincts[i] = image.Pt(1<<x, 1<<y)
	}
	return result, nil
}

// readQuantization 读取QCD或QCC中的量化参数
// 入参: data 参数数据
// 返回: quantization 量化信息, error 错误信息
func readQuantization(data []byte) (quantization, error) {
	if len(data) < 2 {
		return quantization{}, FormatError("quantization length")
	}
	result := quantization{kind: data[0] & 31, guard: int(data[0] >> 5)}
	width := 1
	if result.kind != 0 {
		width = 2
	}
	if result.kind > 2 || (len(data)-1)%width != 0 || (result.kind == 1 && len(data) != 3) {
		return quantization{}, FormatError("quantization style or length")
	}
	count := (len(data) - 1) / width
	if count > 97 {
		return quantization{}, FormatError("quantization subband count")
	}
	result.steps = make([]quantStep, count)
	for i := range result.steps {
		if width == 1 {
			if data[1+i]&7 != 0 {
				return quantization{}, FormatError("quantization reserved bits")
			}
			result.steps[i].exponent = int(data[1+i] >> 3)
		} else {
			v := binary.BigEndian.Uint16(data[1+2*i:])
			result.steps[i] = quantStep{exponent: int(v >> 11), mantissa: v & 2047}
		}
	}
	return result, nil
}

// readMainMarker 读取主头中的编码参数及辅助标记
// 入参: segment 标记段, budget 元数据预算
// 返回: error 错误信息
func (s *streamIndex) readMainMarker(segment markerSegment, budget *layoutBudget) error {
	if handled, err := s.main.parseCodingMarker(segment, len(s.info.Components), budget); handled || err != nil {
		return err
	}
	switch segment.code {
	case markerPPM:
		return s.main.addPacked(segment, budget)
	case markerTLM:
		return s.readTileLengths(segment.data, budget)
	case markerPLM:
		return s.packetLengths.add(segment, budget)
	case markerCOM:
		if len(segment.data) < 2 {
			return FormatError("COM length")
		}
	case markerCRG:
		return s.readRegistration(segment.data)
	case markerSOC, markerSIZ, markerSOD, markerEOC, markerSOP, markerEPH, markerPPT, markerPLT:
		return FormatError("marker not allowed in main header")
	}
	return nil
}

// readTilePart 解析瓦片分段头并跳过数据区
// 入参: ctx 上下文, reader 标记读取器, sot 起始标记, budget 元数据预算, recoverCount 是否允许修正小于实际值的分段总数
// 返回: error 错误信息
func (s *streamIndex) readTilePart(ctx context.Context, reader *markerReader, sot markerSegment, budget *layoutBudget, recoverCount bool) error {
	data := sot.data
	if len(data) != 8 {
		return FormatError("SOT length")
	}
	index := int(binary.BigEndian.Uint16(data))
	number, total := int(data[6]), int(data[7])
	if index >= len(s.tiles) || number > 254 {
		return FormatError("SOT tile index")
	}
	tile := &s.tiles[index]
	if number != len(tile.parts) || (total != 0 && ((!recoverCount && total <= number) || (tile.total != 0 && total != tile.total))) {
		return FormatError("SOT tile-part sequence")
	}
	if total != 0 {
		tile.total = total
	}
	length := int64(binary.BigEndian.Uint32(data[2:]))
	end := sot.offset + length
	if length == 0 {
		end = reader.end - 2
	} else if length < 14 {
		return FormatError("SOT tile-part length")
	}
	if end > reader.end-2 || end < reader.position+2 {
		return FormatError("tile-part exceeds codestream")
	}
	if err := budget.add(1, 256); err != nil {
		return err
	}
	part := &tilePart{start: sot.offset, tile: uint16(index)}
	var header codingHeader
	streamEnd := reader.end
	reader.end = end
	for {
		marker, err := reader.next(ctx)
		if err != nil {
			return err
		}
		if marker.code == markerSOD {
			break
		}
		if marker.code == markerPPT {
			if len(s.main.packed) != 0 {
				return FormatError("PPM and PPT used together")
			}
			if err := header.addPacked(marker, budget); err != nil {
				return err
			}
			continue
		}
		if marker.code == markerPLT {
			if err := part.lengths.add(marker, budget); err != nil {
				return err
			}
			continue
		}
		if marker.code == markerCOM {
			if len(marker.data) < 2 {
				return FormatError("COM length")
			}
			continue
		}
		handled, err := header.parseCodingMarker(marker, len(s.info.Components), budget)
		if err != nil {
			return err
		}
		if !handled {
			switch marker.code {
			case markerSOC, markerSIZ, markerSOT, markerEOC, markerSOP, markerEPH, markerTLM, markerPLM, markerPPM, markerCRG, markerCAP, markerPRF:
				return FormatError("marker not allowed in tile header")
			}
			continue
		}
		if number > 0 && marker.code != markerPOC {
			return FormatError("coding marker outside first tile-part")
		}
	}
	if number == 0 {
		tile.header = header
	} else if len(header.progressions) > 0 && len(tile.header.progressions) == 0 {
		return FormatError("POC missing from first tile-part")
	}
	part.data = inputRange{offset: reader.position, length: end - reader.position}
	part.packed, part.progressions = header.packed, header.progressions
	tile.parts = append(tile.parts, part)
	s.parts = append(s.parts, part)
	reader.position, reader.end = end, streamEnd
	return nil
}

// parameters 按T.800规定的继承顺序确定瓦片编码参数
// 入参: index 瓦片索引
// 返回: tileParameters 有效参数, error 错误信息
func (s *streamIndex) parameters(index int) (tileParameters, error) {
	tile := &s.tiles[index]
	main := &s.main
	defaults := main.defaults
	if tile.header.defaults != nil {
		defaults = tile.header.defaults
	}
	count := len(s.info.Components)
	result := tileParameters{defaults: *defaults, styles: make([]codingStyle, count), quant: make([]quantization, count), roi: make([]uint8, count)}
	for c := range count {
		style := main.defaults.component
		if value, ok := main.coding[c]; ok {
			style = value
		}
		if tile.header.defaults != nil {
			style = tile.header.defaults.component
		}
		if value, ok := tile.header.coding[c]; ok {
			style = value
		}
		quant := *main.quantization
		if value, ok := main.quant[c]; ok {
			quant = value
		}
		if tile.header.quantization != nil {
			quant = *tile.header.quantization
		}
		if value, ok := tile.header.quant[c]; ok {
			quant = value
		}
		if _, err := quant.step(3*style.levels, style.levels); err != nil {
			return tileParameters{}, err
		}
		if style.reversible != (quant.kind == 0) {
			return tileParameters{}, FormatError("wavelet and quantization mismatch")
		}
		result.styles[c], result.quant[c] = style, quant
		result.roi[c] = main.roi[c]
		if value, ok := tile.header.roi[c]; ok {
			result.roi[c] = value
		}
	}
	if defaults.mct {
		if count < 3 {
			return tileParameters{}, FormatError("MCT requires three components")
		}
		for c := 1; c < 3; c++ {
			a, b := s.info.Components[0], s.info.Components[c]
			if a.Precision != b.Precision || a.XStep != b.XStep || a.YStep != b.YStep || result.styles[0].reversible != result.styles[c].reversible {
				return tileParameters{}, FormatError("MCT component mismatch")
			}
		}
	}
	result.volumes = main.progressions
	if len(tile.header.progressions) > 0 {
		result.volumes = tile.volumes
	}
	if len(result.volumes) == 0 {
		result.volumes = []progressionVolume{{order: defaults.order, componentEnd: count, resolutionEnd: 33, layerEnd: defaults.layers}}
	}
	return result, nil
}

// indexProgressions 合并瓦片各分段的渐进范围，供参数查询和后续解码复用
// 入参: budget 元数据预算
// 返回: error 错误信息
func (t *tileIndex) indexProgressions(budget *layoutBudget) error {
	if len(t.header.progressions) == 0 {
		return nil
	}
	count := 0
	for _, part := range t.parts {
		count += len(part.progressions)
	}
	if count == len(t.header.progressions) {
		t.volumes = t.header.progressions
		return nil
	}
	if err := budget.add(uint64(count), 48); err != nil {
		return err
	}
	t.volumes = make([]progressionVolume, 0, count)
	for _, part := range t.parts {
		t.volumes = append(t.volumes, part.progressions...)
	}
	return nil
}

// tileBounds 返回参考网格内裁剪后的瓦片边界
// 入参: index 瓦片索引
// 返回: image.Rectangle 瓦片边界
func (s *streamIndex) tileBounds(index int) image.Rectangle {
	x, y := int64(index%s.columns), int64(index/s.columns)
	x0, y0 := int64(s.tileOrigin.X)+x*int64(s.tileSize[0]), int64(s.tileOrigin.Y)+y*int64(s.tileSize[1])
	b := s.info.Bounds
	return image.Rect(int(max(x0, int64(b.Min.X))), int(max(y0, int64(b.Min.Y))), int(min(x0+int64(s.tileSize[0]), int64(b.Max.X))), int(min(y0+int64(s.tileSize[1]), int64(b.Max.Y))))
}

// reserve 为头部元数据预留内存
// 入参: count 项数, size 单项字节数
// 返回: error 错误信息
func (h *headerReader) reserve(count, size uint64) error {
	n, err := checkedProduct("header memory", count, size, h.limits.MaxMemoryBytes)
	if err != nil {
		return err
	}
	h.memory, err = checkTotal("header memory", h.memory, n, h.limits.MaxMemoryBytes)
	return err
}

// full 在输入限制内读满缓冲区，内存切片模式直接切片复制，保留底层读取错误
// 入参: data 目标缓冲
// 返回: error 错误信息
func (h *headerReader) full(data []byte) error {
	if err := h.ctx.Err(); err != nil {
		return err
	}
	total, err := checkTotal("input", h.read, uint64(len(data)), h.limits.MaxInputBytes)
	if err != nil {
		return err
	}
	if h.data != nil {
		if len(data) == 0 {
			return h.ctx.Err()
		}
		if h.read >= uint64(len(h.data)) {
			return fmt.Errorf("read header: %w", io.EOF)
		}
		if total > uint64(len(h.data)) {
			h.read = uint64(len(h.data))
			return fmt.Errorf("read header: %w", io.ErrUnexpectedEOF)
		}
		copy(data, h.data[h.read:total])
		h.read = total
		return h.ctx.Err()
	}
	err = readFullContext(h.ctx, h.r, data)
	if err != nil {
		return fmt.Errorf("read header: %w", err)
	}
	h.read = total
	return h.ctx.Err()
}

// skip 跳过不影响图像解码的容器内容
// 入参: size 跳过字节数
// 返回: error 错误信息
func (h *headerReader) skip(size uint64) error {
	total, err := checkTotal("input", h.read, size, h.limits.MaxInputBytes)
	if err != nil {
		return err
	}
	if h.data != nil {
		if size == 0 {
			return h.ctx.Err()
		}
		if err := h.ctx.Err(); err != nil {
			return err
		}
		if h.read >= uint64(len(h.data)) {
			return fmt.Errorf("read header: %w", io.EOF)
		}
		if total > uint64(len(h.data)) {
			h.read = uint64(len(h.data))
			return fmt.Errorf("read header: %w", io.ErrUnexpectedEOF)
		}
		h.read = total
		return nil
	}
	var scratch [4096]byte
	for size > 0 {
		n := min(size, uint64(len(scratch)))
		if err := h.full(scratch[:n]); err != nil {
			return err
		}
		size -= n
	}
	return nil
}

// siz 读取SOC后的SIZ标记段，校验图像和瓦片网格
// 返回: Info 图像信息, error 错误信息
func (h *headerReader) siz() (Info, error) {
	var fixed [40]byte
	if err := h.full(fixed[:]); err != nil {
		return Info{}, err
	}
	if binary.BigEndian.Uint16(fixed[:2]) != 0xff51 {
		return Info{}, FormatError("SIZ must follow SOC")
	}
	length := int(binary.BigEndian.Uint16(fixed[2:4]))
	count := int(binary.BigEndian.Uint16(fixed[38:40]))
	if count < 1 || count > 16384 || length != 38+3*count {
		return Info{}, FormatError("SIZ length or component count")
	}
	if err := h.reserve(uint64(count), componentHeaderMemory); err != nil {
		return Info{}, err
	}
	payload := make([]byte, length-2)
	copy(payload[:36], fixed[4:40])
	if err := h.full(payload[36:]); err != nil {
		return Info{}, err
	}
	info, _, _, _, err := parseSIZPayload(payload, h.limits)
	return info, err
}

// box 读取JP2框头并检查长度是否超出父框范围
// 入参: parentEnd 父框末尾的字节偏移
// 返回: string 框类型, uint64 框末尾的字节偏移, error 错误信息
func (h *headerReader) box(parentEnd uint64) (string, uint64, error) {
	start := h.read
	if parentEnd < start || parentEnd-start < 8 {
		return "", 0, FormatError("box header exceeds parent")
	}
	var header [16]byte
	if err := h.full(header[:8]); err != nil {
		return "", 0, err
	}
	size := uint64(binary.BigEndian.Uint32(header[:4]))
	headerSize := uint64(8)
	if size == 1 {
		if parentEnd-start < 16 {
			return "", 0, FormatError("extended box header exceeds parent")
		}
		if err := h.full(header[8:]); err != nil {
			return "", 0, err
		}
		size = binary.BigEndian.Uint64(header[8:])
		headerSize = 16
	} else if size == 0 {
		return string(header[4:8]), parentEnd, nil
	}
	if size < headerSize || size > parentEnd-start {
		return "", 0, FormatError("box length")
	}
	return string(header[4:8]), start + size, nil
}

// jp2 读取JP2头部及码流中的图像信息
// 返回: Info 图像信息, error 错误信息
func (h *headerReader) jp2() (Info, error) {
	var header *jp2Header
	for index := 0; ; index++ {
		kind, end, err := h.box(math.MaxUint64)
		if err != nil {
			return Info{}, err
		}
		if index == 0 && kind != "ftyp" {
			return Info{}, FormatError("missing file type box")
		}
		switch kind {
		case "ftyp":
			if index != 0 {
				return Info{}, FormatError("duplicate file type box")
			}
			if err := h.fileType(end); err != nil {
				return Info{}, err
			}
		case "jp2h":
			if header != nil {
				return Info{}, FormatError("duplicate JP2 header")
			}
			header, err = h.containerHeader(end)
			if err != nil {
				return Info{}, err
			}
		case "jp2c":
			if header == nil {
				return Info{}, FormatError("missing JP2 header")
			}
			original := h.r
			origData := h.data
			if end != math.MaxUint64 {
				if h.data != nil {
					if end < uint64(len(h.data)) {
						h.data = h.data[:end]
					}
				} else {
					h.r = io.LimitReader(original, int64(min(end-h.read, uint64(math.MaxInt64))))
				}
			}
			var soc [2]byte
			if err := h.full(soc[:]); err != nil {
				h.r = original
				h.data = origData
				return Info{}, err
			}
			if soc != [2]byte{0xff, 0x4f} {
				h.r = original
				h.data = origData
				return Info{}, FormatError("codestream signature")
			}
			info, err := h.siz()
			h.r = original
			h.data = origData
			if err != nil {
				return Info{}, err
			}
			return header.apply(info)
		default:
			if err := h.skip(end - h.read); err != nil {
				return Info{}, err
			}
		}
	}
}

// fileType 读取文件类型信息，确认兼容JP2格式
// 入参: end 文件类型框末尾的字节偏移
// 返回: error 错误信息
func (h *headerReader) fileType(end uint64) error {
	length := end - h.read
	if length < 12 || length%4 != 0 {
		return FormatError("file type length")
	}
	var word [4]byte
	compatible := false
	for i := uint64(0); i < length; i += 4 {
		if err := h.full(word[:]); err != nil {
			return err
		}
		if i >= 8 && string(word[:]) == "jp2 " {
			compatible = true
		}
	}
	if !compatible {
		return UnsupportedError("container without JP2 compatibility")
	}
	return nil
}

// containerHeader 解析JP2头部，检查各子框的内容和顺序
// 入参: end JP2头框末尾的字节偏移
// 返回: *jp2Header 图像头部信息, error 错误信息
func (h *headerReader) containerHeader(end uint64) (*jp2Header, error) {
	result := &jp2Header{}
	for index := 0; h.read < end; index++ {
		kind, childEnd, err := h.box(end)
		if err != nil {
			return nil, err
		}
		length := childEnd - h.read
		if index == 0 && kind != "ihdr" {
			return nil, FormatError("image header must be first")
		}
		switch kind {
		case "ihdr":
			if index != 0 || length != 14 {
				return nil, FormatError("image header length or position")
			}
			var data [14]byte
			if err := h.full(data[:]); err != nil {
				return nil, err
			}
			result.height = binary.BigEndian.Uint32(data[:4])
			result.width = binary.BigEndian.Uint32(data[4:8])
			result.components = binary.BigEndian.Uint16(data[8:10])
			result.precision = data[10]
			if result.height == 0 || result.width == 0 || result.components == 0 || result.components > 16384 || data[11] != 7 || data[12] > 1 || data[13] > 1 {
				return nil, FormatError("image header fields")
			}
		case "bpcc":
			if result.bits != nil || length != uint64(result.components) {
				return nil, FormatError("bits per component box")
			}
			if err := h.reserve(length, 1); err != nil {
				return nil, err
			}
			result.bits = make([]byte, int(length))
			if err := h.full(result.bits); err != nil {
				return nil, err
			}
		case "colr":
			if err := h.colorBox(result, length); err != nil {
				return nil, err
			}
		case "cdef":
			if err := h.channelBox(result, length); err != nil {
				return nil, err
			}
		case "pclr":
			if err := h.paletteBox(result, length); err != nil {
				return nil, err
			}
		case "cmap":
			if err := h.mappingBox(result, length); err != nil {
				return nil, err
			}
		case "res ":
			if err := h.resolutionBox(result, childEnd); err != nil {
				return nil, err
			}
		}
		if err := h.skip(childEnd - h.read); err != nil {
			return nil, err
		}
	}
	if !result.hasColor {
		if result.hasFallbackColor {
			result.color = result.fallbackColor
			result.hasColor = true
		} else if result.colorErr != nil {
			return nil, result.colorErr
		}
	}
	if result.components == 0 || !result.hasColor {
		return nil, FormatError("missing image or color header")
	}
	if result.precision == 255 && result.bits == nil {
		return nil, FormatError("missing bits per component box")
	}
	if result.precision != 255 && result.bits != nil {
		return nil, FormatError("unexpected bits per component box")
	}
	if len(result.bits) > 0 {
		varied := false
		for _, depth := range result.bits[1:] {
			varied = varied || depth != result.bits[0]
		}
		if !varied {
			return nil, FormatError("uniform precision in bits per component box")
		}
	}
	return result, nil
}

// colorBox 读取颜色空间信息，按优先级在多colr盒中选择最佳受支持规格
// 入参: header JP2头部信息, length 内容字节数
// 返回: error 错误信息
func (h *headerReader) colorBox(header *jp2Header, length uint64) error {
	if length < 3 {
		return FormatError("color box length")
	}
	var prefix [3]byte
	if err := h.full(prefix[:]); err != nil {
		return err
	}
	prec, approx := int8(prefix[1]), prefix[2]
	switch prefix[0] {
	case 1:
		if length < 7 {
			return FormatError("enumerated color box length")
		}
		var data [4]byte
		if err := h.full(data[:]); err != nil {
			return err
		}
		space := ColorSpace(binary.BigEndian.Uint32(data[:]))
		supported := space == ColorSRGB || space == ColorGray || space == ColorSYCC
		if supported && length != 7 {
			return FormatError("enumerated color box length")
		}
		if supported {
			if !header.hasColor || colorBoxBetter(prec, approx, header.colorPrec, header.colorApprox) {
				h.memory -= uint64(len(header.icc))
				header.color = space
				header.icc = nil
				header.hasColor = true
				header.colorPrec = prec
				header.colorApprox = approx
			}
		} else if !header.hasColor && (!header.hasFallbackColor || colorBoxBetter(prec, approx, header.fallbackPrec, header.fallbackApprox)) {
			header.fallbackColor = space
			header.hasFallbackColor = true
			header.fallbackPrec = prec
			header.fallbackApprox = approx
		}
	case 2, 3:
		if length < 131 {
			return FormatError("ICC profile length")
		}
		if header.hasColor && !colorBoxBetter(prec, approx, header.colorPrec, header.colorApprox) {
			return nil
		}
		if h.configOnly {
			size := length - 3
			if _, err := checkTotal("input", h.read, size, h.limits.MaxInputBytes); err != nil {
				return err
			}
			var hdr [20]byte
			if err := h.full(hdr[:]); err != nil {
				return err
			}
			if uint64(binary.BigEndian.Uint32(hdr[:4])) != size {
				return FormatError("ICC profile header")
			}
			if hdr[8] != 2 && hdr[8] != 4 {
				if header.colorErr == nil {
					header.colorErr = UnsupportedError("ICC profile version")
				}
				return nil
			}
			if class := string(hdr[12:16]); class != "scnr" && class != "mntr" && class != "spac" {
				if header.colorErr == nil {
					header.colorErr = UnsupportedError("JP2 requires an ICC input, display or colorspace profile")
				}
				return nil
			}
			if space := string(hdr[16:20]); space != "GRAY" && space != "RGB " {
				if header.colorErr == nil {
					header.colorErr = UnsupportedError("JP2 requires an ICC gray or matrix RGB profile")
				}
				return nil
			}
			if err := h.reserve(20, 1); err != nil {
				return err
			}
			h.memory -= uint64(len(header.icc))
			iccHead := make([]byte, 20)
			copy(iccHead, hdr[:])
			header.color = ColorUnknown
			header.icc = iccHead
			header.hasColor = true
			header.colorPrec = prec
			header.colorApprox = approx
			return nil
		}
		size, err := checkedProduct("memory", length-3, 1, min(h.limits.MaxMemoryBytes, uint64(^uint(0)>>1)))
		if err != nil {
			return err
		}
		if _, err := checkTotal("input", h.read, size, h.limits.MaxInputBytes); err != nil {
			return err
		}
		if err := h.reserve(size, 1); err != nil {
			return err
		}
		icc := make([]byte, int(size))
		if err := h.full(icc); err != nil {
			h.memory -= size
			return err
		}
		if _, err := readRestrictedICC(h.ctx, icc); err != nil {
			h.memory -= size
			if _, unsupported := err.(UnsupportedError); unsupported {
				if header.colorErr == nil {
					header.colorErr = err
				}
				return nil
			}
			return err
		}
		h.memory -= uint64(len(header.icc))
		header.color = ColorUnknown
		header.icc = icc
		header.hasColor = true
		header.colorPrec = prec
		header.colorApprox = approx
	default:
		if header.colorErr == nil {
			header.colorErr = UnsupportedError("JP2 color method")
		}
	}
	return nil
}

// apply 核对容器与码流的图像信息，合并颜色和分辨率元数据
// 入参: info 码流图像信息
// 返回: Info 合并后的图像信息, error 错误信息
func (h *jp2Header) apply(info Info) (Info, error) {
	if uint64(info.Bounds.Dx()) != uint64(h.width) || uint64(info.Bounds.Dy()) != uint64(h.height) || len(info.Components) != int(h.components) {
		return Info{}, FormatError("container and codestream dimensions differ")
	}
	for i, c := range info.Components {
		b := h.precision
		if b == 255 {
			b = h.bits[i]
		}
		if c.Precision != (b&127)+1 || c.Signed != (b&128 != 0) {
			return Info{}, FormatError("container and codestream precision differs")
		}
	}
	info.ColorSpace = h.color
	info.ICCProfile = h.icc
	info.Channels = h.channels
	info.Mapping, info.Palette = h.mapping, h.palette
	info.CaptureResolution, info.DisplayResolution = h.capture, h.display
	if err := validateInfo(info); err != nil {
		return Info{}, err
	}
	if err := validateColorChannels(info); err != nil {
		return Info{}, err
	}
	return info, nil
}

// next 读取一个标记，码字数据由调用方跳过
// 入参: ctx 上下文
// 返回: markerSegment 标记段, error 错误信息
func (r *markerReader) next(ctx context.Context) (markerSegment, error) {
	result := markerSegment{offset: r.position}
	var data [4]byte
	if err := r.full(ctx, data[:2]); err != nil {
		return result, err
	}
	result.code = binary.BigEndian.Uint16(data[:2])
	if result.code < 0xff00 || result.code == 0xffff || result.code == 0xff00 {
		return result, FormatError("codestream marker")
	}
	switch result.code {
	case markerSOC, markerSOD, markerEOC, markerEPH:
		return result, nil
	}
	if result.code >= 0xff30 && result.code <= 0xff3f {
		return result, nil
	}
	if err := r.full(ctx, data[2:]); err != nil {
		return result, err
	}
	length := int(binary.BigEndian.Uint16(data[2:]))
	if length < 2 {
		return result, FormatError("marker segment length")
	}
	length -= 2
	if int64(length) > r.end-r.position {
		return result, io.ErrUnexpectedEOF
	}
	if uint64(length) > r.limits.MaxMemoryBytes {
		return result, &LimitError{Resource: "marker memory", Limit: r.limits.MaxMemoryBytes, Required: uint64(length)}
	}
	if view, ok := r.source.slice(r.position, int64(length)); ok {
		result.data = view
		r.position += int64(length)
		return result, ctx.Err()
	}
	result.data = make([]byte, length)
	if err := r.full(ctx, result.data); err != nil {
		return result, err
	}
	return result, nil
}

// full 读满目标缓冲区，读取范围不得超出当前头部
// 入参: ctx 上下文, data 接收缓冲
// 返回: error 错误信息
func (r *markerReader) full(ctx context.Context, data []byte) error {
	if r.position < 0 || r.position > r.end || int64(len(data)) > r.end-r.position {
		return io.ErrUnexpectedEOF
	}
	n, err := r.source.readAt(ctx, data, r.position)
	r.position += int64(n)
	if err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return err
}

// parseCodingMarker 读取主头或瓦片分段头中的编码参数
// 入参: segment 标记, count 分量数, budget 元数据预算
// 返回: bool 是否为编码参数, error 错误信息
func (h *codingHeader) parseCodingMarker(segment markerSegment, count int, budget *layoutBudget) (bool, error) {
	data := segment.data
	switch segment.code {
	case markerCOD, markerCOC, markerQCD, markerQCC, markerRGN, markerPOC:
		if err := budget.add(1, uint64(len(data))+256); err != nil {
			return true, err
		}
	default:
		return false, nil
	}
	switch segment.code {
	case markerCOD:
		if h.defaults != nil || len(data) < 10 || data[0]&^7 != 0 || data[1] > byte(CPRL) || binary.BigEndian.Uint16(data[2:]) == 0 || data[4] > 1 {
			return true, FormatError("COD fields or duplication")
		}
		style, err := readCodingStyle(data[5:], data[0]&1 != 0)
		if err != nil {
			return true, err
		}
		h.defaults = &defaultCoding{component: style, order: Progression(data[1]), layers: int(binary.BigEndian.Uint16(data[2:])), mct: data[4] == 1, sop: data[0]&2 != 0, eph: data[0]&4 != 0}
	case markerCOC:
		index, tail, err := markerComponent(data, count)
		if err != nil {
			return true, err
		}
		if _, exists := h.coding[index]; exists || len(tail) < 1 || tail[0]&^1 != 0 {
			return true, FormatError("COC fields or duplication")
		}
		style, err := readCodingStyle(tail[1:], tail[0]&1 != 0)
		if err != nil {
			return true, err
		}
		if h.coding == nil {
			h.coding = make(map[int]codingStyle)
		}
		h.coding[index] = style
	case markerQCD:
		if h.quantization != nil {
			return true, FormatError("duplicate QCD")
		}
		quant, err := readQuantization(data)
		if err != nil {
			return true, err
		}
		h.quantization = &quant
	case markerQCC:
		index, tail, err := markerComponent(data, count)
		if err != nil {
			return true, err
		}
		if _, exists := h.quant[index]; exists {
			return true, FormatError("duplicate QCC")
		}
		quant, err := readQuantization(tail)
		if err != nil {
			return true, err
		}
		if h.quant == nil {
			h.quant = make(map[int]quantization)
		}
		h.quant[index] = quant
	case markerRGN:
		index, tail, err := markerComponent(data, count)
		if err != nil {
			return true, err
		}
		if _, exists := h.roi[index]; exists || len(tail) != 2 || tail[0] != 0 {
			return true, FormatError("RGN fields or duplication")
		}
		if h.roi == nil {
			h.roi = make(map[int]uint8)
		}
		h.roi[index] = tail[1]
	case markerPOC:
		if h.progressions != nil {
			return true, FormatError("duplicate POC")
		}
		var err error
		h.progressions, err = readProgressions(data, count)
		return true, err
	}
	return true, nil
}

// addPacked 记录PPT或PPM数据位置，不复制包头内容
// 入参: segment 标记段, budget 元数据预算
// 返回: error 错误信息
func (h *codingHeader) addPacked(segment markerSegment, budget *layoutBudget) error {
	if len(segment.data) < 2 {
		return FormatError("packed packet header length")
	}
	index := segment.data[0]
	if _, exists := h.packed[index]; exists {
		return FormatError("duplicate packed packet header index")
	}
	if err := budget.add(1, 64); err != nil {
		return err
	}
	if h.packed == nil {
		h.packed = make(map[byte]inputRange)
	}
	h.packed[index] = inputRange{offset: segment.offset + 5, length: int64(len(segment.data) - 1)}
	return nil
}

// step 返回指定子带的量化参数，派生量化时按子带调整指数
// 入参: band 子带序号, levels 分解级数
// 返回: quantStep 量化参数, error 错误信息
func (q quantization) step(band, levels int) (quantStep, error) {
	if levels < 0 || levels > 32 || band < 0 || band > 3*levels || len(q.steps) == 0 {
		return quantStep{}, FormatError("quantization subband index")
	}
	if q.kind == 1 {
		step := q.steps[0]
		if band > 0 {
			step.exponent -= (band - 1) / 3
		}
		return step, nil
	}
	if len(q.steps) < 3*levels+1 {
		return quantStep{}, FormatError("missing subband quantization")
	}
	return q.steps[band], nil
}

// readTileLengths 读取TLM各条目并限制临时索引内存
// 入参: data 标记段内容, budget 索引预算
// 返回: error 错误信息
func (s *streamIndex) readTileLengths(data []byte, budget *layoutBudget) error {
	if len(data) < 4 {
		return FormatError("TLM length")
	}
	index, style := data[0], data[1]
	if _, exists := s.tileLengths[index]; exists {
		return FormatError("duplicate TLM index")
	}
	tileWidth, lengthWidth := int((style>>4)&3), 2+2*int((style>>6)&1)
	width := tileWidth + lengthWidth
	if style&0x8f != 0 || tileWidth == 3 || (len(data)-2)%width != 0 {
		return FormatError("TLM fields")
	}
	count := (len(data) - 2) / width
	for pos := 2; pos < len(data); pos += width {
		if tileWidth == 1 && data[pos] == 255 {
			return FormatError("TLM tile index")
		}
		if tileWidth == 2 && binary.BigEndian.Uint16(data[pos:]) == 65535 {
			return FormatError("TLM tile index")
		}
		length := uint32(binary.BigEndian.Uint16(data[pos+tileWidth:]))
		if lengthWidth == 4 {
			length = binary.BigEndian.Uint32(data[pos+tileWidth:])
		}
		if length < 14 {
			return FormatError("TLM tile-part length")
		}
	}
	if err := budget.add(1, uint64(count)*8+128); err != nil {
		return err
	}
	entries := make([]tileLength, count)
	for i := range entries {
		pos := 2 + i*width
		entry := &entries[i]
		entry.tile = 65535
		if tileWidth == 1 {
			entry.tile = uint16(data[pos])
		} else if tileWidth == 2 {
			entry.tile = binary.BigEndian.Uint16(data[pos:])
		}
		entry.length = uint32(binary.BigEndian.Uint16(data[pos+tileWidth:]))
		if lengthWidth == 4 {
			entry.length = binary.BigEndian.Uint32(data[pos+tileWidth:])
		}
	}
	if s.tileLengths == nil {
		s.tileLengths = make(map[byte][]tileLength)
	}
	s.tileLengths[index] = entries
	return nil
}

// validateTileLengths 按Ztlm顺序核对全部SOT分段，校验后释放临时表
// 入参: ctx 上下文, budget 索引预算
// 返回: error 错误信息
func (s *streamIndex) validateTileLengths(ctx context.Context, budget *layoutBudget) error {
	if len(s.tileLengths) == 0 {
		return ctx.Err()
	}
	position, implicit := 0, false
	for index := range 256 {
		for _, entry := range s.tileLengths[byte(index)] {
			if err := ctx.Err(); err != nil {
				return err
			}
			if position >= len(s.parts) {
				return FormatError("extra TLM tile-part")
			}
			part := s.parts[position]
			tile := int(entry.tile)
			if entry.tile == 65535 {
				implicit, tile = true, position
			}
			if tile != int(part.tile) || int64(entry.length) != part.data.offset+part.data.length-part.start {
				return FormatError("TLM disagrees with SOT tile-part")
			}
			position++
		}
	}
	if position != len(s.parts) {
		return FormatError("missing TLM tile-part")
	}
	if implicit {
		if len(s.parts) != len(s.tiles) {
			return FormatError("implicit TLM requires one tile-part per tile")
		}
		for i, part := range s.parts {
			if int(part.tile) != i {
				return FormatError("implicit TLM tile order")
			}
		}
	}
	s.releaseTileLengths(budget)
	return nil
}

// releaseTileLengths 释放TLM临时索引及其内存预算
// 入参: budget 索引预算
func (s *streamIndex) releaseTileLengths(budget *layoutBudget) {
	for _, entries := range s.tileLengths {
		budget.used -= uint64(cap(entries))*8 + 128
	}
	s.tileLengths = nil
}
