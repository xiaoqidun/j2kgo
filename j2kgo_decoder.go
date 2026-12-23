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
	"io"
	"math"
	"math/bits"
	"sync"
)

// errTilePartEnd 表示当前瓦片分段已读完
var errTilePartEnd = errors.New("end of tile-part")

// halfExpTable 预计算0.5*2^k查找表，与math.Ldexp逐位等价
var halfExpTable = makeHalfExpTable()

// Decoder 保存输入、解码索引与可复用小波工作池，输入流由调用方关闭
// 使用后不可复制；关闭解码器前，调用方须保持输入内容可读且不变
// 同一解码器的并发及重入调用共用内部内存预算
type Decoder struct {
	mu              sync.Mutex
	source          *inputSource
	index           *streamIndex
	info            Info
	options         DecodeOptions
	cache           []tileCache
	wavelet         *waveletPool
	tilePools       []*waveletPool
	heldMemory      uint64
	losslessChecked bool
	losslessValue   bool
	closed          bool
}

// packetByteReader 按连续切片零拷贝或瓦片分段缓冲流式读取数据包头
type packetByteReader struct {
	ctx      context.Context
	source   *inputSource
	position int64
	end      int64
	bufStart int64
	buf      []byte
	data     []byte
	start    int
	count    int
}

// tileSamples 保存小波逆变换后的分量样本，尚未进行分量逆变换和直流偏移恢复
type tileSamples struct {
	bounds   image.Rectangle
	int32s   []int32
	float32s []float32
	integers []int64
	floats   []float64
	pooled   bool
}

// compBandMeta 保存多分量合并码块解码时各分量的写回参数
type compBandMeta struct {
	stride     int
	reversible bool
	style      CodeBlockStyle
	roi        uint8
}

// tileBatchLayouts 保存瓦片当前批次各分量的降分辨率分区、裁剪窗口、32位紧凑标志与量化参数
type tileBatchLayouts struct {
	compLayouts [4]componentLayout
	areas       [4]image.Rectangle
	useCompact  [4]bool
	quants      [4]quantization
}

// init 向image包注册JP2和J2K解码器
func init() {
	image.RegisterFormat("jp2", "\x00\x00\x00\x0cjP  \r\n\x87\n", Decode, DecodeConfig)
	image.RegisterFormat("j2k", "\xff\x4f\xff\x51", Decode, DecodeConfig)
}

// NewDecoder 检查码流并建立解码索引，不解码图像样本
// 输入为*bytes.Reader或提供Bytes方法时自动走零拷贝直读快路；Warning仅在建立索引时使用，不由解码器保留
// 入参: ctx Context, r 输入流, opts 解码选项
// 返回: *Decoder 解码器, error 错误信息
func NewDecoder(ctx context.Context, r io.Reader, opts *DecodeOptions) (*Decoder, error) {
	options, err := decodeOptions(opts)
	if err != nil {
		return nil, err
	}
	source, err := newInputSource(ctx, r, options.Limits)
	if err != nil {
		return nil, err
	}
	return newDecoderFromSource(ctx, source, options)
}

// NewDecoderAt 基于随机读取接口检查码流并建立解码索引，不解码图像样本
// 输入为*bytes.Reader或提供Bytes方法时自动走零拷贝直读快路；Warning仅在建立索引时使用，不由解码器保留
// 入参: ctx Context, r 随机读取输入流, size 输入字节长度, opts 解码选项
// 返回: *Decoder 解码器, error 错误信息
func NewDecoderAt(ctx context.Context, r io.ReaderAt, size int64, opts *DecodeOptions) (*Decoder, error) {
	options, err := decodeOptions(opts)
	if err != nil {
		return nil, err
	}
	source, err := newReaderAtInputSource(ctx, r, size, options.Limits)
	if err != nil {
		return nil, err
	}
	return newDecoderFromSource(ctx, source, options)
}

// NewDecoderBytes 基于只读字节切片零拷贝检查码流并建立解码索引，不解码图像样本
// 关闭解码器前，调用方须保持data内容不变；Warning仅在建立索引时使用，不由解码器保留
// 入参: ctx Context, data 输入字节切片, opts 解码选项
// 返回: *Decoder 解码器, error 错误信息
func NewDecoderBytes(ctx context.Context, data []byte, opts *DecodeOptions) (*Decoder, error) {
	options, err := decodeOptions(opts)
	if err != nil {
		return nil, err
	}
	source, err := newBytesInputSource(ctx, data, options.Limits)
	if err != nil {
		return nil, err
	}
	return newDecoderFromSource(ctx, source, options)
}

// Decode 解码为标准图像，多分量裸码流需使用DecodeContext指定颜色空间
// 入参: r 输入流
// 返回: image.Image 图像, error 错误信息
func Decode(r io.Reader) (image.Image, error) {
	return DecodeContext(context.Background(), r, nil)
}

// DecodeContext 在资源限制内解码并转换为标准图像，不关闭调用方的输入流
// 入参: ctx Context, r 输入流, opts 解码选项
// 返回: image.Image 图像, error 错误信息
func DecodeContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Image, error) {
	d, err := NewDecoder(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	defer d.Close()
	limits := d.options.Limits
	info := d.info
	info.Bounds = reduceBounds(info.Bounds, d.options.Reduce)
	plan, err := makeDisplayPlan(ctx, info)
	if err != nil {
		return nil, err
	}
	memory, err := plan.memory(limits)
	if err != nil {
		return nil, err
	}
	workers := d.options.Workers
	if memory >= d.options.Limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "display memory", Limit: d.options.Limits.MaxMemoryBytes, Required: memory + 1}
	}
	d.options.Limits.MaxMemoryBytes -= memory
	if canDirectDisplay(info, plan) {
		m, err := func() (image.Image, error) {
			d.mu.Lock()
			defer d.mu.Unlock()
			m, err := d.decodeDirectDisplay(ctx, plan)
			d.releaseIndex()
			return m, err
		}()
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	raster, pool, err := func() (*Raster, *waveletPool, error) {
		d.mu.Lock()
		defer d.mu.Unlock()
		raster, err := d.decodeRegionPooled(ctx, d.info.Bounds, true)
		pool := d.wavelet
		d.releaseIndex()
		return raster, pool, err
	}()
	if err != nil {
		return nil, err
	}
	defer raster.release()
	live := rasterMetadataSize(raster.info) + uint64(len(info.ICCProfile))
	for _, component := range raster.components {
		live += uint64(len(component.data))
	}
	if _, err := checkTotal("display memory", live, memory, limits.MaxMemoryBytes); err != nil {
		return nil, err
	}
	limits.MaxMemoryBytes -= live
	return renderRasterImageWithPool(ctx, raster, plan, limits, workers, pool)
}

// Info 返回完整分辨率的图像信息副本，解码器关闭后返回零值
// 返回: Info 图像信息
func (d *Decoder) Info() Info {
	d.mu.Lock()
	defer d.mu.Unlock()
	return cloneInfo(d.info)
}

// Reversible 以O(1)时间检查当前解码配置下码流头是否全部采用可逆5/3小波无量化且未降分辨率
// 仅查主头与瓦片头参数，不解析数据包头，解码器关闭后返回false
// 返回: bool 是否采用可逆无量化编码配置
func (d *Decoder) Reversible() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return !d.closed && d.info.Reversible && d.options.Reduce == 0
}

// Lossless 检查当前解码配置下图像是否采用可逆无量化且完整无截断的无损编码，仅解析包头不解码像素
// 非可逆9/7、带量化或降分辨率配置以O(1)直接返回false，不解析数据包头
// 首次校验产生的瓦片包索引在内存预算允许时保留供同解码器后续解码复用
// 入参: ctx 上下文
// 返回: bool 是否无损编码, error 错误信息
func (d *Decoder) Lossless(ctx context.Context) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return false, fmt.Errorf("decoder is closed")
	}
	if !d.info.Reversible || d.options.Reduce > 0 {
		return false, nil
	}
	if d.losslessChecked {
		return d.losslessValue, nil
	}
	limits, err := d.decodeLimits()
	if err != nil {
		return false, err
	}
	canCache := len(d.cache) == 0 && len(d.index.tiles) <= 64
	cacheBudget := min(uint64(8<<20), limits.MaxMemoryBytes/4)
	var cached []tileCache
	var cachedUsed uint64
	if canCache && cacheBudget > uint64(len(d.index.tiles))*32 {
		cached = make([]tileCache, 0, len(d.index.tiles))
		cachedUsed = uint64(len(d.index.tiles)) * 32
	} else {
		canCache = false
	}
	lossless := true
	for tile := range d.index.tiles {
		var prepared *tileDecoding
		if existing := d.cachedTile(tile); existing != nil {
			prepared = existing
		} else {
			region := image.Rectangle{}
			tileLimits := limits
			keep := false
			if canCache && cachedUsed < cacheBudget {
				region = reduceBounds(d.index.tileBounds(tile), d.options.Reduce)
				tileLimits.MaxMemoryBytes = min(limits.MaxMemoryBytes-cachedUsed, cacheBudget-cachedUsed)
				keep = true
			}
			prepared, err = d.prepareTile(ctx, tile, region, tileLimits)
			if err != nil && keep {
				var limitErr *LimitError
				if errors.As(err, &limitErr) {
					canCache = false
					cached = nil
					cachedUsed = 0
					prepared, err = d.prepareTile(ctx, tile, image.Rectangle{}, limits)
				}
			}
			if err != nil {
				return false, err
			}
			if keep && canCache {
				if cachedUsed+prepared.memory <= cacheBudget {
					cached = append(cached, tileCache{index: tile, budget: prepared.memory, tile: prepared})
					cachedUsed += prepared.memory
				} else {
					canCache = false
					cached = nil
					cachedUsed = 0
				}
			}
		}
		if prepared.truncated {
			lossless = false
			break
		}
		for _, layout := range prepared.layouts {
			for _, resolution := range layout.resolutions {
				for _, precinct := range resolution.precincts {
					for _, band := range precinct.bands {
						for _, block := range band.blocks {
							if block.passes > 0 && block.retainedPasses < 3*block.bitPlanes-2 {
								lossless = false
								break
							}
						}
						if !lossless {
							break
						}
					}
					if !lossless {
						break
					}
				}
				if !lossless {
					break
				}
			}
			if !lossless {
				break
			}
		}
		if !lossless {
			break
		}
	}
	if len(cached) > 0 && len(d.cache) == 0 {
		d.cache = cached
	}
	d.losslessChecked = true
	d.losslessValue = lossless
	return lossless, ctx.Err()
}

// Close 释放解码索引、工作池与内部缓存，可重复调用，不关闭调用方输入流
// 返回: error 错误信息
func (d *Decoder) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, pool := range d.tilePools {
		if pool != nil && pool != d.wavelet {
			pool.close()
		}
	}
	d.tilePools = nil
	if d.wavelet != nil {
		d.wavelet.close()
		d.wavelet = nil
	}
	d.releaseIndex()
	d.closed = true
	d.losslessChecked = false
	d.losslessValue = false
	d.info = Info{}
	return nil
}

// Decode 解码原始分量，保留精度、符号和采样间隔
// 入参: ctx 上下文
// 返回: *Raster 原始图像, error 错误信息
func (d *Decoder) Decode(ctx context.Context) (*Raster, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.decodeRegion(ctx, d.info.Bounds)
}

// DecodeRegion 解码指定区域，输出坐标使用Reduce指定的分辨率
// 为显示保留的相邻样本不会扩大返回图像的边界
// 入参: ctx 上下文, bounds 完整分辨率下的参考网格区域
// 返回: *Raster 区域图像, error 错误信息
func (d *Decoder) DecodeRegion(ctx context.Context, bounds image.Rectangle) (*Raster, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.decodeRegion(ctx, bounds)
}

// ReadByte 读取包头字节，不越过瓦片分段
// 返回: byte 字节, error 错误信息
func (r *packetByteReader) ReadByte() (byte, error) {
	if r.start < r.count {
		value := r.data[r.start]
		r.start++
		r.position++
		return value, nil
	}
	if err := r.fill(); err != nil {
		return 0, err
	}
	value := r.data[0]
	r.start = 1
	r.position++
	return value, nil
}

// Reduction 在宽高均满足目标尺寸的前提下，返回可用的最大缩减级数，不读取图像样本
// 目标尺寸按参考网格计算；零值、超出原图的尺寸及调色板图像均返回零
// 入参: size 目标尺寸，宽高须均为正数或均为零
// 返回: int 分辨率缩减级数, error 参数或解码器状态错误
func (d *Decoder) Reduction(size image.Point) (int, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.reduction(size)
}

// DecodeSize 按目标尺寸选择码流分辨率并解码原始分量，不进行像素重采样
// 指定尺寸时仅覆盖本次解码的Reduce选项，零值沿用原选项
// 入参: ctx Context, size 目标参考网格尺寸，宽高须均为正数或均为零
// 返回: *Raster 原始分量图像，尺寸可能大于目标, error 错误信息
func (d *Decoder) DecodeSize(ctx context.Context, size image.Point) (*Raster, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	reduce, err := d.reduction(size)
	if err != nil {
		return nil, err
	}
	if size == (image.Point{}) {
		return d.decodeRegion(ctx, d.info.Bounds)
	}
	d.clearTileCache()
	oldReduce := d.options.Reduce
	d.options.Reduce = reduce
	defer func() {
		d.clearTileCache()
		d.options.Reduce = oldReduce
	}()
	return d.decodeRegion(ctx, d.info.Bounds)
}

// newDecoderFromSource 基于已校验输入源解析容器头与码流索引并构建解码器
// 入参: ctx Context, source 输入源, options 解码选项
// 返回: *Decoder 解码器, error 错误信息
func newDecoderFromSource(ctx context.Context, source *inputSource, options DecodeOptions) (*Decoder, error) {
	limits := options.Limits
	if source.memory() >= limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "decoder memory", Limit: limits.MaxMemoryBytes, Required: source.memory() + 1}
	}
	limits.MaxMemoryBytes -= source.memory()
	extent, header, err := locateCodestream(ctx, source, limits)
	if err != nil {
		return nil, err
	}
	if header != nil {
		used := uint64(len(header.bits)) + colorMetadataSize(Info{ICCProfile: header.icc, Channels: header.channels, Mapping: header.mapping, Palette: header.palette})
		if used >= limits.MaxMemoryBytes {
			return nil, &LimitError{Resource: "header memory", Limit: limits.MaxMemoryBytes, Required: used + 1}
		}
		limits.MaxMemoryBytes -= used
	}
	index, err := readCodestream(ctx, source, extent, limits, options.Warning)
	if err != nil {
		return nil, err
	}
	if header != nil {
		index.info, err = header.apply(index.info)
		if err != nil {
			return nil, err
		}
	}
	index.info, err = decodingColor(index.info, options.ColorSpace)
	if err != nil {
		return nil, err
	}
	if options.Reduce > index.minLevels {
		return nil, FormatError("requested resolution reduction exceeds decomposition levels")
	}
	options.Warning = nil
	return &Decoder{source: source, index: index, info: index.info, options: options}, nil
}

// releaseIndex 释放输入源、码流索引与瓦片缓存，保留持久化工作池供后续阶段复用
func (d *Decoder) releaseIndex() {
	d.source, d.index = nil, nil
	d.clearTileCache()
}

// ensureWaveletPool 惰性创建或扩容解码器复用的小波工作池，调用前须持有解码器锁
// 入参: workers 请求并发上限
// 返回: *waveletPool 小波工作池
func (d *Decoder) ensureWaveletPool(workers int) *waveletPool {
	n := resolveWorkers(workers)
	if n <= 1 {
		return nil
	}
	if d.wavelet != nil && d.wavelet.capacity() < n {
		if len(d.tilePools) > 0 && d.tilePools[0] == d.wavelet {
			d.tilePools[0] = nil
		}
		d.wavelet.close()
		d.wavelet = nil
	}
	if d.wavelet == nil {
		d.wavelet = newWaveletPool(n)
	}
	return d.wavelet
}

// ensureTilePools 为多瓦片并发解码提供持久化小波工作池数组，首槽复用解码器主池，调用前须持有解码器锁
// 入参: tileWorkers 瓦片级并发数, innerWorkers 单瓦片内并发数
// 返回: []*waveletPool 持久化工作池切片
func (d *Decoder) ensureTilePools(tileWorkers, innerWorkers int) []*waveletPool {
	if tileWorkers <= 0 || innerWorkers <= 1 {
		return nil
	}
	if len(d.tilePools) < tileWorkers {
		grown := make([]*waveletPool, tileWorkers)
		copy(grown, d.tilePools)
		d.tilePools = grown
	}
	d.tilePools[0] = d.ensureWaveletPool(innerWorkers)
	for i := 1; i < tileWorkers; i++ {
		if d.tilePools[i] != nil && d.tilePools[i].capacity() < innerWorkers {
			d.tilePools[i].close()
			d.tilePools[i] = nil
		}
		if d.tilePools[i] == nil {
			d.tilePools[i] = newWaveletPool(innerWorkers)
		}
	}
	return d.tilePools[:tileWorkers]
}

// decodeRegion 分配独立区域图像并解码所需瓦片，调用前须持有解码器锁
// 入参: ctx Context, bounds 完整分辨率下的参考网格区域
// 返回: *Raster 区域图像, error 错误信息
func (d *Decoder) decodeRegion(ctx context.Context, bounds image.Rectangle) (*Raster, error) {
	return d.decodeRegionPooled(ctx, bounds, false)
}

// decodeRegionPooled 按是否池化选项分配区域图像并解码所需瓦片，调用前须持有解码器锁
// 入参: ctx Context, bounds 完整分辨率下的参考网格区域, pooled 是否使用有界平面池
// 返回: *Raster 区域图像, error 错误信息
func (d *Decoder) decodeRegionPooled(ctx context.Context, bounds image.Rectangle, pooled bool) (*Raster, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.closed {
		return nil, fmt.Errorf("decoder is closed")
	}
	info := d.info
	bounds = bounds.Intersect(info.Bounds)
	info.Bounds = reduceBounds(bounds, d.options.Reduce)
	info = reduceResolution(info, d.options.Reduce)
	if info.Bounds.Empty() {
		return nil, fmt.Errorf("requested region has no image samples")
	}
	limits, err := d.decodeLimits()
	if err != nil {
		return nil, err
	}
	live := d.options.Limits.MaxMemoryBytes - limits.MaxMemoryBytes
	available := limits
	if memory := d.tileCacheMemory(); memory != 0 {
		if memory >= available.MaxMemoryBytes {
			d.clearTileCache()
		} else {
			available.MaxMemoryBytes -= memory
		}
	}
	result, err := newRasterExtentPooled(ctx, info, reduceBounds(d.info.Bounds, d.options.Reduce), d.options.Reduce, available, pooled)
	var limitErr *LimitError
	if err != nil && len(d.cache) != 0 && errors.As(err, &limitErr) {
		d.clearTileCache()
		result, err = newRasterExtentPooled(ctx, info, reduceBounds(d.info.Bounds, d.options.Reduce), d.options.Reduce, limits, pooled)
	}
	if err != nil {
		return nil, err
	}
	for _, component := range result.components {
		live += uint64(len(component.data))
	}
	live += rasterMetadataSize(info)
	if live >= d.options.Limits.MaxMemoryBytes {
		result.release()
		return nil, &LimitError{Resource: "decoder memory", Limit: d.options.Limits.MaxMemoryBytes, Required: live + 1}
	}
	limits.MaxMemoryBytes = d.options.Limits.MaxMemoryBytes - live
	if err := d.decodeSupportingTiles(ctx, result, limits, -1); err != nil {
		result.release()
		return nil, err
	}
	return result, nil
}

// decodeLimits 扣除输入、主索引及仍在使用的瓦片索引，调用前须持有解码器锁
// 返回: Limits 解码可用资源, error 内存预算错误
func (d *Decoder) decodeLimits() (Limits, error) {
	limits := d.options.Limits
	live := d.index.memory + colorMetadataSize(d.info) + d.source.memory() + d.heldMemory
	if live >= limits.MaxMemoryBytes {
		return Limits{}, &LimitError{Resource: "decoder memory", Limit: limits.MaxMemoryBytes, Required: live + 1}
	}
	limits.MaxMemoryBytes -= live
	return limits, nil
}

// decodeOptions 校验解码选项并填充默认资源限制
// 入参: opts 解码选项
// 返回: DecodeOptions 已补充默认值的选项, error 错误信息
func decodeOptions(opts *DecodeOptions) (DecodeOptions, error) {
	var options DecodeOptions
	if opts != nil {
		options = *opts
	}
	if options.Reduce < 0 || options.Reduce > 32 || options.MaxLayers < 0 || options.Workers < 0 || (options.ColorSpace != ColorUnknown && options.ColorSpace != ColorGray && options.ColorSpace != ColorSRGB && options.ColorSpace != ColorSYCC) {
		return options, fmt.Errorf("invalid decode options")
	}
	options.Limits = options.Limits.normalized()
	return options, nil
}

// decodingColor 为颜色空间未知的裸码流补充调用方指定的颜色空间
// 入参: info 图像信息, space 调用方颜色空间
// 返回: Info 图像信息, error 错误信息
func decodingColor(info Info, space ColorSpace) (Info, error) {
	if space == ColorUnknown {
		return info, nil
	}
	if len(info.ICCProfile) != 0 || (info.ColorSpace != ColorUnknown && info.ColorSpace != space) {
		return Info{}, FormatError("color option conflicts with image specification")
	}
	info.ColorSpace = space
	if err := validateColorChannels(info); err != nil {
		return Info{}, err
	}
	return info, nil
}

// locateCodestream 定位裸码流或JP2容器内的首个码流
// 入参: ctx 上下文, source 输入源, limits 资源限制
// 返回: inputRange 码流范围, *jp2Header 容器头, error 错误信息
func locateCodestream(ctx context.Context, source *inputSource, limits Limits) (inputRange, *jp2Header, error) {
	h := &headerReader{ctx: ctx, r: source.reader(ctx), limits: limits}
	var signature [12]byte
	if err := h.full(signature[:2]); err != nil {
		return inputRange{}, nil, err
	}
	if signature[0] == 255 && signature[1] == 0x4f {
		return inputRange{length: source.size}, nil, nil
	}
	if err := h.full(signature[2:]); err != nil {
		return inputRange{}, nil, err
	}
	if string(signature[:]) != "\x00\x00\x00\x0cjP  \r\n\x87\n" {
		return inputRange{}, nil, FormatError("signature")
	}
	var header *jp2Header
	for index := 0; h.read < uint64(source.size); index++ {
		kind, end, err := h.box(uint64(source.size))
		if err != nil {
			return inputRange{}, nil, err
		}
		if index == 0 && kind != "ftyp" {
			return inputRange{}, nil, FormatError("missing file type box")
		}
		switch kind {
		case "ftyp":
			if index != 0 {
				return inputRange{}, nil, FormatError("duplicate file type box")
			}
			if err := h.fileType(end); err != nil {
				return inputRange{}, nil, err
			}
		case "jp2h":
			if header != nil {
				return inputRange{}, nil, FormatError("duplicate JP2 header")
			}
			header, err = h.containerHeader(end)
			if err != nil {
				return inputRange{}, nil, err
			}
		case "jp2c":
			if header == nil {
				return inputRange{}, nil, FormatError("missing JP2 header")
			}
			return inputRange{offset: int64(h.read), length: int64(end - h.read)}, header, nil
		default:
			if err := h.skip(end - h.read); err != nil {
				return inputRange{}, nil, err
			}
		}
	}
	return inputRange{}, nil, FormatError("missing codestream box")
}

// decodeTile 解码一个瓦片并将重建样本写入原始分量，复用解码器小波工作池
// 入参: ctx 上下文, tile 瓦片索引, result 目标图像, limits 可用资源限制
// 返回: error 错误信息
func (d *Decoder) decodeTile(ctx context.Context, tile int, result *Raster, limits Limits) error {
	return d.decodeTileWorkers(ctx, tile, result, limits, d.options.Workers, d.ensureWaveletPool(d.options.Workers))
}

// decodeTileWorkers 按指定并发上限和小波工作池解码一个瓦片并将重建样本写入原始分量
// 入参: ctx Context, tile 瓦片索引, result 目标图像, limits 可用资源限制, workers 瓦片内并发上限, pool 可复用小波工作池
// 返回: error 错误信息
func (d *Decoder) decodeTileWorkers(ctx context.Context, tile int, result *Raster, limits Limits, workers int, pool *waveletPool) error {
	prepared, err := d.prepareTile(ctx, tile, result.supportBounds(), limits)
	if err != nil {
		return err
	}
	if prepared.memory >= limits.MaxMemoryBytes {
		return &LimitError{Resource: "tile memory", Limit: limits.MaxMemoryBytes, Required: prepared.memory + 1}
	}
	limits.MaxMemoryBytes -= prepared.memory
	return d.reconstructTileWorkers(ctx, prepared, result, limits, workers, pool)
}

// prepareTile 建立可复用的瓦片解码索引，不分配整幅图像样本
// 入参: ctx 上下文, tile 瓦片索引, region 降低分辨率后的参考网格区域, limits 资源限制
// 返回: *tileDecoding 瓦片解码状态, error 错误信息
func (d *Decoder) prepareTile(ctx context.Context, tile int, region image.Rectangle, limits Limits) (*tileDecoding, error) {
	budget := layoutBudget{limit: limits.MaxMemoryBytes}
	if err := budget.add(uint64(len(d.info.Components)), 256); err != nil {
		return nil, err
	}
	if err := budget.add(1, 48); err != nil {
		return nil, err
	}
	params, err := d.index.parameters(tile)
	if err != nil {
		return nil, err
	}
	layouts := make([]componentLayout, len(params.styles))
	bounds := d.index.tileBounds(tile)
	for c, style := range params.styles {
		layouts[c], err = makeComponentLayout(ctx, bounds, d.info.Components[c], style, params.quant[c], &budget)
		if err != nil {
			return nil, err
		}
		layouts[c].roi = params.roi[c]
		for r := range layouts[c].resolutions {
			for p := range layouts[c].resolutions[r].precincts {
				for b := range layouts[c].resolutions[r].precincts[p].bands {
					band := &layouts[c].resolutions[r].precincts[p].bands[b]
					band.maxPlanes += int(params.roi[c])
				}
			}
		}
		selectRegionBlocks(&layouts[c], componentBounds(region, d.info.Components[c]), d.options.Reduce)
	}
	truncated, err := d.readTilePackets(ctx, tile, params, layouts, limits, &budget)
	if err != nil {
		return nil, err
	}
	return &tileDecoding{params: params, layouts: layouts, memory: budget.used, truncated: truncated}, nil
}

// reconstructTile 根据瓦片索引重建目标分量并执行分量逆变换，复用解码器小波工作池
// 入参: ctx 上下文, tile 瓦片解码状态, result 目标图像, limits 可用资源限制
// 返回: error 错误信息
func (d *Decoder) reconstructTile(ctx context.Context, tile *tileDecoding, result *Raster, limits Limits) error {
	return d.reconstructTileWorkers(ctx, tile, result, limits, d.options.Workers, d.ensureWaveletPool(d.options.Workers))
}

// reconstructTileWorkers 按指定并发上限和小波工作池合并多分量并发重建并写入原始分量
// 入参: ctx Context, tile 瓦片解码状态, result 目标图像, limits 可用资源限制, workers 瓦片内并发上限, pool 可复用小波工作池
// 返回: error 错误信息
func (d *Decoder) reconstructTileWorkers(ctx context.Context, tile *tileDecoding, result *Raster, limits Limits, workers int, pool *waveletPool) error {
	params, layouts := tile.params, tile.layouts
	for first := 0; first < len(layouts); {
		minCount := 1
		if first == 0 && params.defaults.mct {
			minCount = 3
		}
		maxCount := min(4, len(layouts)-first)
		var windows [4]image.Rectangle
		var precisions [4]uint8
		for c := range maxCount {
			windows[c] = result.components[first+c].storage
			precisions[c] = d.info.Components[first+c].Precision
		}
		if minCount == 3 {
			mctWin := windows[0].Union(windows[1]).Union(windows[2])
			windows[0], windows[1], windows[2] = mctWin, mctWin, mctWin
		}
		batch := d.prepareTileBatchLayouts(tile, first, minCount, maxCount, windows[:maxCount], precisions[:maxCount])
		rolled := 0
		for rCount := maxCount; rCount >= minCount; rCount-- {
			if canUseRollingComponents(batch.compLayouts[:rCount], batch.areas[:rCount], batch.useCompact[:rCount], limits, workers) {
				if err := reconstructRollingToRaster(ctx, d.source, batch.compLayouts[:rCount], batch.quants[:rCount], precisions[:rCount], result.components[first:first+rCount], minCount == 3, batch.useCompact[0], limits, workers, pool); err != nil {
					return err
				}
				rolled = rCount
				break
			}
		}
		if rolled > 0 {
			first += rolled
			continue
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
		stored := 0
		if minCount == 3 {
			c0, c1, c2 := &result.components[first], &result.components[first+1], &result.components[first+2]
			if canFuseMCTStoreU8(c0, c1, c2, samples[0], samples[1], samples[2]) {
				if err := storeMCTTileSamplesU8Workers(ctx, pool, c0, c1, c2, samples[0], samples[1], samples[2], params.styles[0].reversible, workers); err != nil {
					releaseSamples()
					return err
				}
				stored = 3
			} else {
				if err := applyColorTransformWithPool(ctx, pool, [3]tileSamples{samples[0], samples[1], samples[2]}, params.styles[0].reversible, true, workers); err != nil {
					releaseSamples()
					return err
				}
			}
		}
		if count-stored >= 2 && canBatchStoreTileSamples(result.components[first+stored:first+count], samples[stored:count]) {
			if err := storeTileSamplesBatchWorkers(ctx, pool, result.components[first+stored:first+count], samples[stored:count], workers); err != nil {
				releaseSamples()
				return err
			}
		} else {
			for c := stored; c < count; c++ {
				if err := storeTileSamplesWorkers(ctx, pool, &result.components[first+c], samples[c], workers); err != nil {
					releaseSamples()
					return err
				}
			}
		}
		releaseSamples()
		first += count
	}
	return nil
}

// prepareTileBatchLayouts 计算瓦片当前批次各分量的降分辨率分区、裁剪窗口、32位紧凑标志与量化参数
// 入参: tile 瓦片解码状态, first 起始分量索引, minCount 最小合批分量数, maxCount 最大合批分量数, windows 目标窗口切片, precisions 分量精度切片
// 返回: tileBatchLayouts 批次分区与量化参数汇总
func (d *Decoder) prepareTileBatchLayouts(tile *tileDecoding, first, minCount, maxCount int, windows []image.Rectangle, precisions []uint8) tileBatchLayouts {
	params, layouts := tile.params, tile.layouts
	var batch tileBatchLayouts
	for c := range maxCount {
		layout := layouts[first+c]
		layout.bounds = reduceBounds(layout.bounds, d.options.Reduce)
		layout.coding.levels -= d.options.Reduce
		layout.resolutions = layout.resolutions[:layout.coding.levels+1]
		batch.compLayouts[c] = layout
		batch.areas[c] = layout.bounds.Intersect(windows[c])
		batch.quants[c] = params.quant[first+c]
	}
	if minCount == 3 {
		use32 := params.styles[first].reversible
		useF32 := !params.styles[first].reversible
		for c := range 3 {
			if use32 && !canUseInt32Wavelet(&batch.compLayouts[c], precisions[c]) {
				use32 = false
			}
			if useF32 && precisions[c] > 12 {
				useF32 = false
			}
		}
		compact := use32 || useF32
		batch.useCompact[0], batch.useCompact[1], batch.useCompact[2] = compact, compact, compact
		for c := 3; c < maxCount; c++ {
			if params.styles[first+c].reversible {
				batch.useCompact[c] = canUseInt32Wavelet(&batch.compLayouts[c], precisions[c])
			} else {
				batch.useCompact[c] = precisions[c] <= 12
			}
		}
		return batch
	}
	for c := range maxCount {
		if params.styles[first+c].reversible {
			batch.useCompact[c] = canUseInt32Wavelet(&batch.compLayouts[c], precisions[c])
		} else {
			batch.useCompact[c] = precisions[c] <= 12
		}
	}
	return batch
}

// reconstructTileBatch 按内存预算合并同瓦片多分量，统一并发执行码块解码与小波逆变换
// 入参: ctx Context, tile 瓦片解码状态, minCount 最小合批分量数, maxCount 最大合批分量数, precisions 各分量精度, batch 已计算的批次分区参数, limits 可用资源限制, workers 并发上限, pool 可复用工作池
// 返回: [4]tileSamples 各分量重建样本, int 实际合批分量数, error 错误信息
func (d *Decoder) reconstructTileBatch(ctx context.Context, tile *tileDecoding, minCount, maxCount int, precisions []uint8, batch *tileBatchLayouts, limits Limits, workers int, pool *waveletPool) ([4]tileSamples, int, error) {
	var samples [4]tileSamples
	compLayouts, areas, useCompact, quants := &batch.compLayouts, &batch.areas, &batch.useCompact, &batch.quants
	count := maxCount
	if count > minCount {
		normLimits := limits.normalized()
		for count > minCount {
			var sampleMem, maxScratch uint64
			overflow := false
			for c := range count {
				elem := uint64(8)
				if useCompact[c] {
					elem = 4
				}
				area := areas[c]
				var n uint64
				if area == compLayouts[c].bounds {
					n = uint64(area.Dx()) * uint64(area.Dy())
					sc := uint64(max(area.Dx(), area.Dy())) * 2 * elem
					if sc > maxScratch {
						maxScratch = sc
					}
				} else {
					for cur, a := compLayouts[c].coding.levels, area; cur >= 0 && !a.Empty(); cur-- {
						win := a
						if cur > 0 {
							win = waveletWindow(a, reduceBounds(compLayouts[c].bounds, compLayouts[c].coding.levels-cur), compLayouts[c].coding.reversible)
						}
						wn := uint64(win.Dx()) * uint64(win.Dy())
						if wn > n {
							n = wn
						}
						a = reduceBounds(win, 1)
					}
				}
				mem := n * elem
				if mem > normLimits.MaxMemoryBytes || sampleMem > normLimits.MaxMemoryBytes-mem {
					overflow = true
					break
				}
				sampleMem += mem
			}
			headroom := maxScratch + 262144
			if !overflow && sampleMem < normLimits.MaxMemoryBytes && normLimits.MaxMemoryBytes-sampleMem > headroom {
				break
			}
			count--
		}
	}
	runBatch := func(n int) ([4]tileSamples, error) {
		var out [4]tileSamples
		releaseOut := func() {
			for c := range n {
				out[c].release()
			}
		}
		if n >= 2 {
			allFull := true
			for c := range n {
				if areas[c] != compLayouts[c].bounds {
					allFull = false
					break
				}
			}
			if allFull {
				return reconstructComponentsFull(ctx, d.source, compLayouts[:n], quants[:n], precisions[:n], useCompact[:n], limits, workers, pool)
			}
			sameWindow := areas[0] != compLayouts[0].bounds && !areas[0].Empty()
			if sameWindow {
				for c := 1; c < n; c++ {
					if compLayouts[c].bounds != compLayouts[0].bounds || areas[c] != areas[0] ||
						compLayouts[c].coding.levels != compLayouts[0].coding.levels ||
						compLayouts[c].coding.reversible != compLayouts[0].coding.reversible ||
						useCompact[c] != useCompact[0] {
						sameWindow = false
						break
					}
				}
			}
			if sameWindow {
				return reconstructRegionsMulti(ctx, d.source, compLayouts[:n], quants[:n], precisions[:n], useCompact[0], areas[0], limits, workers, pool, tile.blockCache)
			}
		}
		remaining := limits
		var err error
		for c := range n {
			layout := &compLayouts[c]
			area := areas[c]
			if area == layout.bounds {
				out[c], err = reconstructComponent(ctx, d.source, layout, quants[c], precisions[c], useCompact[c], remaining, workers, pool)
			} else {
				out[c], err = reconstructRegion(ctx, d.source, layout, quants[c], precisions[c], useCompact[c], area, remaining, workers, pool, tile.blockCache)
			}
			if err != nil {
				releaseOut()
				return out, err
			}
			used := uint64(len(out[c].int32s)+len(out[c].float32s))*4 + uint64(len(out[c].integers)+len(out[c].floats))*8
			if used >= remaining.MaxMemoryBytes {
				releaseOut()
				return out, &LimitError{Resource: "tile samples", Limit: remaining.MaxMemoryBytes, Required: used + 1}
			}
			remaining.MaxMemoryBytes -= used
		}
		return out, nil
	}
	var err error
	samples, err = runBatch(count)
	if err != nil && count > minCount {
		var limitErr *LimitError
		if errors.As(err, &limitErr) {
			count = minCount
			samples, err = runBatch(count)
		}
	}
	if err != nil {
		return [4]tileSamples{}, 0, err
	}
	return samples, count, nil
}

// readTilePackets 顺序读取各瓦片分段的数据包，按分段复用流式缓冲和贡献切片
// 入参: ctx 上下文, tile 瓦片索引, params 有效参数, layouts 分量分区, limits 资源限制, budget 累计预算
// 返回: bool 是否发生数据包或码字尾部截断, error 错误信息
func (d *Decoder) readTilePackets(ctx context.Context, tile int, params tileParameters, layouts []componentLayout, limits Limits, budget *layoutBudget) (bool, error) {
	ppm := len(d.index.main.packed) > 0
	tileParts := d.index.tiles[tile].parts
	packed := ppm
	for _, part := range tileParts {
		packed = packed || len(part.packed) > 0
	}
	headers := &packedHeaders{ctx: ctx, source: d.source}
	if !ppm {
		defer func() { budget.used -= uint64(cap(headers.ranges)) * 16 }()
	}
	partBuf := acquirePacketBuf()
	defer releasePacketBuf(partBuf)
	var parts []packetContribution
	defer func() { budget.used -= uint64(cap(parts)) * 24 }()
	partArena := packetPartArena{initialCap: min(max(2, params.defaults.layers), 4)}
	var stream packetByteReader
	sequence := 0
	truncated := false
	var lengths packetLengthReader
	var mainCache, tileCache, mergeCache *packetLengthBuffer
	for _, part := range tileParts {
		if part.plm != nil || len(part.plt) > 0 {
			if err := budget.add(1, 1024); err != nil {
				return false, err
			}
			defer func() { budget.used -= 1024 }()
			mainCache, tileCache, mergeCache = &packetLengthBuffer{}, &packetLengthBuffer{}, &packetLengthBuffer{}
			lengths.buffer = tileCache
			break
		}
	}
	volumeCount := len(params.volumes)
	tilePOC := len(d.index.tiles[tile].header.progressions) > 0
	if tilePOC {
		volumeCount = 0
	}
	for partIndex, part := range tileParts {
		last := partIndex == len(tileParts)-1
		plm := packetLengthReader{ranges: part.plm, buffer: mainCache}
		if len(part.plt) > 0 {
			var err error
			lengths, err = mergePacketLengths(ctx, d.source, lengths, packetLengthReader{ranges: part.plt, buffer: mergeCache})
			if err != nil {
				return false, err
			}
			if lengths.buffer == mergeCache {
				tileCache, mergeCache = mergeCache, tileCache
			}
		}
		if tilePOC {
			volumeCount += len(part.progressions)
		}
		if ppm {
			headers = &packedHeaders{ctx: ctx, source: d.source, ranges: part.headers}
			for _, span := range part.headers {
				headers.remaining += span.length
			}
		} else if len(part.packed) > 0 {
			ranges, err := orderedPacked(part.packed, budget)
			if err != nil {
				return false, err
			}
			err = headers.append(ranges, budget)
			budget.used -= uint64(len(ranges)) * 16
			if err != nil {
				return false, err
			}
		}
		position, end := part.data.offset, part.data.offset+part.data.length
		stream.reset(ctx, d.source, position, end, partBuf[:])
		trailing := int64(-1)
		for _, volume := range params.volumes[:volumeCount] {
			volume.layerEnd = min(volume.layerEnd, params.defaults.layers)
			err := walkPacketVolumeBudget(ctx, layouts, volume, limits, budget, func(address packetAddress) error {
				if (!packed && position == end) || (packed && headers.remaining == 0) {
					if last && (d.options.MaxLayers == 0 || address.layer < d.options.MaxLayers) {
						truncated = true
					}
					return errTilePartEnd
				}
				if packed && !ppm && position == end && !last && (part.plm == nil || plm.empty()) {
					if part.plm != nil || lengths.empty() {
						return errTilePartEnd
					}
					if trailing < 0 {
						var err error
						trailing, err = headers.trailingEmptyPackets(lengths, tileParts[partIndex+1:], params.defaults.eph, budget, func(current packedHeaders, future []*tilePart, limit int64) (int64, error) {
							return zeroPacketPrefix(ctx, current, future, layouts, params, limits, budget, limit)
						})
						if err != nil {
							return err
						}
					}
					if trailing == 0 {
						return errTilePartEnd
					}
					trailing--
				}
				start, missingSOP := position, int64(0)
				var marker [6]byte
				if last && packed && params.defaults.sop && end-position == 1 {
					stream.seek(position)
					if err := stream.peek(marker[:1]); err != nil {
						return err
					}
					if marker[0] == 255 {
						position, missingSOP = end, 5
					}
				}
				if end-position >= 2 {
					stream.seek(position)
					if err := stream.peek(marker[:2]); err != nil {
						return err
					}
					if binary.BigEndian.Uint16(marker[:2]) == markerSOP {
						if !params.defaults.sop {
							return FormatError("unexpected SOP")
						}
						if end-position < 6 {
							if !last {
								return FormatError("incomplete SOP")
							}
							available := int(end - position)
							if err := stream.peek(marker[:available]); err != nil {
								return err
							}
							if (available >= 3 && marker[2] != 0) || (available >= 4 && marker[3] != 4) || (available >= 5 && marker[4] != byte(sequence>>8)) {
								return FormatError("SOP sequence or length")
							}
							position = end
							truncated = true
							if !packed {
								if err := checkPacketLengths(ctx, d.source, &plm, &lengths, part.plm != nil, position-start, -1, false); err != nil {
									return err
								}
								return errTilePartEnd
							}
							missingSOP = int64(6 - available)
						} else {
							if err := stream.peek(marker[:]); err != nil {
								return err
							}
							if binary.BigEndian.Uint16(marker[2:]) != 4 || int(binary.BigEndian.Uint16(marker[4:])) != sequence&65535 {
								return FormatError("SOP sequence or length")
							}
							position += 6
						}
					}
				}
				var r packetBits
				if packed {
					if err := headers.beginPacket(); err != nil {
						return err
					}
					r.source = headers
				} else {
					stream.seek(position)
					r.stream = &stream
				}
				var err error
				parts, err = readPacketHeader(ctx, &r, address.area.bands, address.layer, params.styles[address.component].style, parts)
				if err != nil {
					if last && packetHeaderTruncated(err, &stream, headers, packed) {
						position = end
						truncated = true
						if err := checkPacketLengths(ctx, d.source, &plm, &lengths, part.plm != nil, position-start, -1, false); err != nil {
							return err
						}
						return errTilePartEnd
					}
					return err
				}
				if params.defaults.eph {
					for i := range 2 {
						if packed {
							marker[i], err = headers.ReadByte()
						} else {
							marker[i], err = stream.ReadByte()
						}
						if err != nil {
							if last && packetHeaderTruncated(err, &stream, headers, packed) {
								position = end
								truncated = true
								if err := checkPacketLengths(ctx, d.source, &plm, &lengths, part.plm != nil, position-start, -1, false); err != nil {
									return err
								}
								return errTilePartEnd
							}
							return err
						}
						if marker[i] != byte(uint16(markerEPH)>>uint(8*(1-i))) {
							return FormatError("missing EPH")
						}
					}
				}
				if !packed {
					position = stream.position
				}
				hasLengths := part.plm != nil || !lengths.empty()
				declared := position - start + missingSOP
				if hasLengths {
					for _, contribution := range parts {
						if int64(contribution.length) > math.MaxInt64-declared {
							return FormatError("packet length overflow")
						}
						declared += int64(contribution.length)
					}
				}
				retain := (d.options.MaxLayers == 0 || address.layer < d.options.MaxLayers) && address.resolution <= params.styles[address.component].levels-d.options.Reduce
				var bodyTruncated bool
				position, bodyTruncated, err = locatePacketPrefix(parts, position, end, retain, last, &partArena)
				if err != nil {
					return err
				}
				if bodyTruncated {
					truncated = true
				}
				sequence++
				if !hasLengths {
					return nil
				}
				optionalSOP := last && packed && params.defaults.sop && start == end
				return checkPacketLengths(ctx, d.source, &plm, &lengths, part.plm != nil, position-start, declared, optionalSOP)
			})
			if errors.Is(err, errTilePartEnd) {
				break
			}
			if err != nil {
				return false, err
			}
		}
		if position != end || (ppm && headers.remaining != 0) {
			return false, FormatError("unconsumed tile-part data")
		}
		if !plm.empty() {
			return false, FormatError("unconsumed PLM packet lengths")
		}
	}
	if headers.remaining != 0 {
		return false, FormatError("unconsumed PPT packet headers")
	}
	if !lengths.empty() {
		return false, FormatError("unconsumed PLT packet lengths")
	}
	return truncated, nil
}

// packetHeaderTruncated 判断包头是否因超出声明范围而被截断
// 入参: err 包头错误, input 包内读取器, headers 集中包头, packed 是否使用集中包头
// 返回: bool 是否在声明边界处截断
func packetHeaderTruncated(err error, input *packetByteReader, headers *packedHeaders, packed bool) bool {
	if !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrUnexpectedEOF) {
		return false
	}
	if packed {
		return headers.remaining == 0
	}
	return input.position == input.end
}

// reset 重置流式包头读取器到指定区间，底层内存连续时直接零拷贝绑定切片
// 入参: ctx Context, source 输入源, start 区间起点, end 区间终点, buf 可复用缓冲，可为nil
func (r *packetByteReader) reset(ctx context.Context, source *inputSource, start, end int64, buf []byte) {
	r.ctx, r.source, r.position, r.end, r.bufStart = ctx, source, start, end, start
	if sub, ok := source.slice(start, end-start); ok {
		r.data, r.buf, r.start, r.count = sub, nil, 0, len(sub)
		return
	}
	r.buf, r.data, r.start, r.count = buf, nil, 0, 0
}

// seek 将读取位置移动到区间内指定偏移，命中当前缓冲窗口时直接更新索引
// 入参: pos 目标偏移
func (r *packetByteReader) seek(pos int64) {
	if pos >= r.bufStart && pos <= r.bufStart+int64(r.count) {
		r.position = pos
		r.start = int(pos - r.bufStart)
		return
	}
	r.position = pos
	r.bufStart = pos
	r.start = 0
	r.count = 0
}

// fill 从当前位置填充流式读取缓冲，不越过瓦片分段末尾
// 返回: error 错误信息
func (r *packetByteReader) fill() error {
	if r.position >= r.end {
		return io.EOF
	}
	if len(r.buf) == 0 {
		r.buf = make([]byte, 256)
	}
	n := int(min(int64(len(r.buf)), r.end-r.position))
	read, err := r.source.readAt(r.ctx, r.buf[:n], r.position)
	if err != nil {
		return err
	}
	r.data = r.buf[:read]
	r.bufStart = r.position
	r.start = 0
	r.count = read
	return nil
}

// peek 在不推进读取位置的前提下查看后续字节，优先直接从当前缓冲拷贝
// 入参: dst 目标字节缓冲
// 返回: error 错误信息
func (r *packetByteReader) peek(dst []byte) error {
	n := len(dst)
	if n == 0 {
		return nil
	}
	if r.end-r.position < int64(n) {
		return io.ErrUnexpectedEOF
	}
	if r.count-r.start >= n {
		copy(dst, r.data[r.start:r.start+n])
		return nil
	}
	if err := r.fill(); err != nil {
		return err
	}
	if r.count-r.start < n {
		return io.ErrUnexpectedEOF
	}
	copy(dst, r.data[r.start:r.start+n])
	return nil
}

// storeTileSamplesWorkers 恢复直流偏移，将重建样本限制在有效值域内并复用工作池按行条带安全并行写入目标分量
// 入参: ctx Context, pool 持久化工作池，可为nil, target 目标分量, source 重建样本, workers 并发上限
// 返回: error 错误信息
func storeTileSamplesWorkers(ctx context.Context, pool *waveletPool, target *Component, source tileSamples, workers int) error {
	bounds := source.bounds.Intersect(target.storage)
	if bounds.Empty() {
		return nil
	}
	lo, hi := sampleRange(target.info)
	offset := int64(0)
	if !target.info.Signed {
		offset = int64(1) << (target.info.Precision - 1)
	}
	loAdj, hiAdj := lo-offset, hi-offset
	srcStride := source.bounds.Dx()
	dstStride := target.storage.Dx()
	width, height := bounds.Dx(), bounds.Dy()
	xShiftSrc := bounds.Min.X - source.bounds.Min.X
	xShiftDst := bounds.Min.X - target.storage.Min.X
	yMin := bounds.Min.Y
	minRows := max(16, colorParallelSamples/max(1, width))
	if source.int32s != nil {
		lo32, hi32, off32 := int32(loAdj), int32(hiAdj), int32(offset)
		if target.width == 1 {
			return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
				for dy := start; dy < end; dy++ {
					if (dy-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					y := yMin + dy
					srcRow := source.int32s[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
					dstRow := target.data[(y-target.storage.Min.Y)*dstStride+xShiftDst : (y-target.storage.Min.Y)*dstStride+xShiftDst+width]
					simdStoreComponentI32ToU8(dstRow, srcRow, lo32, hi32, off32)
				}
				return nil
			})
		}
		if target.width == 2 {
			return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
				for dy := start; dy < end; dy++ {
					if (dy-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					y := yMin + dy
					srcRow := source.int32s[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
					dstOff := ((y-target.storage.Min.Y)*dstStride + xShiftDst) * 2
					dstRow := target.data[dstOff : dstOff+width*2]
					simdStoreComponentI32ToU16(dstRow, srcRow, lo32, hi32, off32)
				}
				return nil
			})
		}
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			srcRow := source.int32s[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
			for i, v := range srcRow {
				if v < lo32 {
					v = lo32
				} else if v > hi32 {
					v = hi32
				}
				target.setSample(bounds.Min.X+i, y, int64(v+off32))
			}
		}
		return nil
	}
	if source.integers != nil {
		if target.width == 1 {
			return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
				for dy := start; dy < end; dy++ {
					if (dy-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					y := yMin + dy
					srcRow := source.integers[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
					dstRow := target.data[(y-target.storage.Min.Y)*dstStride+xShiftDst : (y-target.storage.Min.Y)*dstStride+xShiftDst+width]
					_ = dstRow[width-1]
					for i, v := range srcRow {
						if v < loAdj {
							v = loAdj
						} else if v > hiAdj {
							v = hiAdj
						}
						dstRow[i] = byte(v + offset)
					}
				}
				return nil
			})
		}
		if target.width == 2 {
			return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
				for dy := start; dy < end; dy++ {
					if (dy-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					y := yMin + dy
					srcRow := source.integers[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
					dstOff := ((y-target.storage.Min.Y)*dstStride + xShiftDst) * 2
					dstRow := target.data[dstOff : dstOff+width*2]
					_ = dstRow[width*2-1]
					for i, v := range srcRow {
						if v < loAdj {
							v = loAdj
						} else if v > hiAdj {
							v = hiAdj
						}
						binary.LittleEndian.PutUint16(dstRow[i*2:], uint16(v+offset))
					}
				}
				return nil
			})
		}
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			srcRow := source.integers[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
			for i, v := range srcRow {
				value := max(loAdj, min(hiAdj, v)) + offset
				target.setSample(bounds.Min.X+i, y, value)
			}
		}
		return nil
	}
	if source.float32s != nil {
		fLo, fHi, fOff := float32(lo), float32(hi), float32(offset)
		bias32 := int32(-lo)
		fBias := float32(bias32)
		if target.width == 1 {
			return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
				for dy := start; dy < end; dy++ {
					if (dy-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					y := yMin + dy
					srcRow := source.float32s[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
					dstRow := target.data[(y-target.storage.Min.Y)*dstStride+xShiftDst : (y-target.storage.Min.Y)*dstStride+xShiftDst+width]
					simdStoreComponentF32ToU8(dstRow, srcRow, fLo, fHi, fOff, fBias, bias32)
				}
				return nil
			})
		}
		if target.width == 2 {
			return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
				for dy := start; dy < end; dy++ {
					if (dy-start)&31 == 0 {
						if err := wctx.Err(); err != nil {
							return err
						}
					}
					y := yMin + dy
					srcRow := source.float32s[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
					dstOff := ((y-target.storage.Min.Y)*dstStride + xShiftDst) * 2
					dstRow := target.data[dstOff : dstOff+width*2]
					simdStoreComponentF32ToU16(dstRow, srcRow, fLo, fHi, fOff, fBias, bias32)
				}
				return nil
			})
		}
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			srcRow := source.float32s[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
			for i, v := range srcRow {
				val := v + fOff
				if val < fLo {
					val = fLo
				} else if val > fHi {
					val = fHi
				}
				target.setSample(bounds.Min.X+i, y, int64(int32(val+fBias+0.5)-bias32))
			}
		}
		return nil
	}
	fLo, fHi, fOff := float64(lo), float64(hi), float64(offset)
	bias64 := -lo
	fBias := float64(bias64)
	if target.width == 1 {
		return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
			for dy := start; dy < end; dy++ {
				if (dy-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				y := yMin + dy
				srcRow := source.floats[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
				dstRow := target.data[(y-target.storage.Min.Y)*dstStride+xShiftDst : (y-target.storage.Min.Y)*dstStride+xShiftDst+width]
				_ = dstRow[width-1]
				if bias64 == 0 {
					for i, v := range srcRow {
						val := v + fOff
						if val < 0 {
							val = 0
						} else if val > fHi {
							val = fHi
						}
						dstRow[i] = byte(int64(val + 0.5))
					}
					continue
				}
				for i, v := range srcRow {
					val := v + fOff
					if val < fLo {
						val = fLo
					} else if val > fHi {
						val = fHi
					}
					dstRow[i] = byte(int64(val+fBias+0.5) - bias64)
				}
			}
			return nil
		})
	}
	if target.width == 2 {
		return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
			for dy := start; dy < end; dy++ {
				if (dy-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				y := yMin + dy
				srcRow := source.floats[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
				dstOff := ((y-target.storage.Min.Y)*dstStride + xShiftDst) * 2
				dstRow := target.data[dstOff : dstOff+width*2]
				_ = dstRow[width*2-1]
				if bias64 == 0 {
					for i, v := range srcRow {
						val := v + fOff
						if val < 0 {
							val = 0
						} else if val > fHi {
							val = fHi
						}
						binary.LittleEndian.PutUint16(dstRow[i*2:], uint16(int64(val+0.5)))
					}
					continue
				}
				for i, v := range srcRow {
					val := v + fOff
					if val < fLo {
						val = fLo
					} else if val > fHi {
						val = fHi
					}
					binary.LittleEndian.PutUint16(dstRow[i*2:], uint16(int64(val+fBias+0.5)-bias64))
				}
			}
			return nil
		})
	}
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		srcRow := source.floats[(y-source.bounds.Min.Y)*srcStride+xShiftSrc : (y-source.bounds.Min.Y)*srcStride+xShiftSrc+width]
		for i, v := range srcRow {
			val := v + fOff
			if val < fLo {
				val = fLo
			} else if val > fHi {
				val = fHi
			}
			target.setSample(bounds.Min.X+i, y, int64(val+fBias+0.5)-bias64)
		}
	}
	return nil
}

// canFuseMCTStoreU8 判断前三分量是否满足单趟融合RCT/ICT并写出8位分量平面的条件
// 入参: c0 R分量, c1 G分量, c2 B分量, s0 亮度样本, s1 蓝差样本, s2 红差样本
// 返回: bool 是否可走单趟融合写出路径
func canFuseMCTStoreU8(c0, c1, c2 *Component, s0, s1, s2 tileSamples) bool {
	if c0.width != 1 || c1.width != 1 || c2.width != 1 {
		return false
	}
	if c0.info.Precision != c1.info.Precision || c0.info.Precision != c2.info.Precision || c0.info.Signed != c1.info.Signed || c0.info.Signed != c2.info.Signed {
		return false
	}
	if c0.storage != c1.storage || c0.storage != c2.storage || s0.bounds != s1.bounds || s0.bounds != s2.bounds {
		return false
	}
	return (s0.int32s != nil && s1.int32s != nil && s2.int32s != nil) || (s0.float32s != nil && s1.float32s != nil && s2.float32s != nil)
}

// storeMCTTileSamplesU8Workers 单趟融合执行RCT或ICT分量逆变换并将裁剪偏移后的8位样本直接写入三个分量平面
// 入参: ctx Context, pool 持久化工作池，可为nil, c0 R分量, c1 G分量, c2 B分量, s0 亮度样本, s1 蓝差样本, s2 红差样本, reversible 是否可逆变换, workers 并发上限
// 返回: error 错误信息
func storeMCTTileSamplesU8Workers(ctx context.Context, pool *waveletPool, c0, c1, c2 *Component, s0, s1, s2 tileSamples, reversible bool, workers int) error {
	if reversible {
		if len(s0.int32s) != len(s1.int32s) || len(s0.int32s) != len(s2.int32s) {
			return FormatError("component transform dimensions")
		}
	} else if len(s0.float32s) != len(s1.float32s) || len(s0.float32s) != len(s2.float32s) {
		return FormatError("component transform dimensions")
	}
	bounds := s0.bounds.Intersect(c0.storage)
	if bounds.Empty() {
		return ctx.Err()
	}
	lo, hi := sampleRange(c0.info)
	offset := int64(0)
	if !c0.info.Signed {
		offset = int64(1) << (c0.info.Precision - 1)
	}
	srcStride := s0.bounds.Dx()
	dstStride := c0.storage.Dx()
	width, height := bounds.Dx(), bounds.Dy()
	xShiftSrc := bounds.Min.X - s0.bounds.Min.X
	xShiftDst := bounds.Min.X - c0.storage.Min.X
	yMin := bounds.Min.Y
	minRows := max(16, (colorParallelSamples/3)/max(1, width))
	if reversible {
		lo32, hi32, off32 := int32(lo-offset), int32(hi-offset), int32(offset)
		return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
			for dy := start; dy < end; dy++ {
				if (dy-start)&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				y := yMin + dy
				srcOff := (y-s0.bounds.Min.Y)*srcStride + xShiftSrc
				dstOff := (y-c0.storage.Min.Y)*dstStride + xShiftDst
				simdRCTStoreU8(
					c0.data[dstOff:dstOff+width],
					c1.data[dstOff:dstOff+width],
					c2.data[dstOff:dstOff+width],
					s0.int32s[srcOff:srcOff+width],
					s1.int32s[srcOff:srcOff+width],
					s2.int32s[srcOff:srcOff+width],
					lo32, hi32, off32,
				)
			}
			return nil
		})
	}
	fLo, fHi, fOff := float32(lo), float32(hi), float32(offset)
	bias32 := int32(-lo)
	fBias := float32(bias32)
	return runStripeWorkersWithPool(ctx, pool, workers, height, minRows, true, func(wctx context.Context, start, end int) error {
		for dy := start; dy < end; dy++ {
			if (dy-start)&31 == 0 {
				if err := wctx.Err(); err != nil {
					return err
				}
			}
			y := yMin + dy
			srcOff := (y-s0.bounds.Min.Y)*srcStride + xShiftSrc
			dstOff := (y-c0.storage.Min.Y)*dstStride + xShiftDst
			simdICTStoreU8(
				c0.data[dstOff:dstOff+width],
				c1.data[dstOff:dstOff+width],
				c2.data[dstOff:dstOff+width],
				s0.float32s[srcOff:srcOff+width],
				s1.float32s[srcOff:srcOff+width],
				s2.float32s[srcOff:srcOff+width],
				fLo, fHi, fOff, fBias, bias32,
			)
		}
		return nil
	})
}

// canBatchStoreTileSamples 判断多个无分量变换的同构分量是否可合并为单次并行写回屏障
// 入参: targets 目标分量切片, sources 样本切片
// 返回: bool 是否可合并写回
func canBatchStoreTileSamples(targets []Component, sources []tileSamples) bool {
	if len(targets) < 2 {
		return false
	}
	w0 := targets[0].width
	if w0 != 1 && w0 != 2 {
		return false
	}
	b0 := sources[0].bounds.Intersect(targets[0].storage)
	if b0.Empty() {
		return false
	}
	for i := 1; i < len(targets); i++ {
		if targets[i].width != w0 || sources[i].bounds.Intersect(targets[i].storage) != b0 {
			return false
		}
		if (sources[i].int32s != nil) != (sources[0].int32s != nil) || (sources[i].float32s != nil) != (sources[0].float32s != nil) {
			return false
		}
	}
	return sources[0].int32s != nil || sources[0].float32s != nil
}

// storeTileSamplesBatchWorkers 在单次工作池屏障内并行将多个同构分量样本写入目标分量平面
// 入参: ctx Context, pool 持久化工作池，可为nil, targets 目标分量切片, sources 重建样本切片, workers 并发上限
// 返回: error 错误信息
func storeTileSamplesBatchWorkers(ctx context.Context, pool *waveletPool, targets []Component, sources []tileSamples, workers int) error {
	count := len(targets)
	bounds := sources[0].bounds.Intersect(targets[0].storage)
	width, height := bounds.Dx(), bounds.Dy()
	totalRows := count * height
	minRows := max(16, colorParallelSamples/max(1, width))
	var lo32, hi32, off32, bias32 [4]int32
	var fLo, fHi, fOff, fBias [4]float32
	for c := range count {
		lo, hi := sampleRange(targets[c].info)
		offset := int64(0)
		if !targets[c].info.Signed {
			offset = int64(1) << (targets[c].info.Precision - 1)
		}
		lo32[c], hi32[c], off32[c] = int32(lo-offset), int32(hi-offset), int32(offset)
		fLo[c], fHi[c], fOff[c] = float32(lo), float32(hi), float32(offset)
		bias32[c] = int32(-lo)
		fBias[c] = float32(bias32[c])
	}
	yMin := bounds.Min.Y
	wBytes := targets[0].width
	isI32 := sources[0].int32s != nil
	return runStripeWorkersWithPool(ctx, pool, workers, totalRows, minRows, true, func(wctx context.Context, start, end int) error {
		c, dy := start/height, start%height
		for rem := end - start; rem > 0; {
			take := min(rem, height-dy)
			target := &targets[c]
			src := sources[c]
			srcStride := src.bounds.Dx()
			dstStride := target.storage.Dx()
			xShiftSrc := bounds.Min.X - src.bounds.Min.X
			xShiftDst := bounds.Min.X - target.storage.Min.X
			for k := range take {
				if k&31 == 0 {
					if err := wctx.Err(); err != nil {
						return err
					}
				}
				y := yMin + dy + k
				srcOff := (y-src.bounds.Min.Y)*srcStride + xShiftSrc
				dstOff := ((y-target.storage.Min.Y)*dstStride + xShiftDst) * wBytes
				if isI32 {
					if wBytes == 1 {
						simdStoreComponentI32ToU8(target.data[dstOff:dstOff+width], src.int32s[srcOff:srcOff+width], lo32[c], hi32[c], off32[c])
					} else {
						simdStoreComponentI32ToU16(target.data[dstOff:dstOff+width*2], src.int32s[srcOff:srcOff+width], lo32[c], hi32[c], off32[c])
					}
				} else if wBytes == 1 {
					simdStoreComponentF32ToU8(target.data[dstOff:dstOff+width], src.float32s[srcOff:srcOff+width], fLo[c], fHi[c], fOff[c], fBias[c], bias32[c])
				} else {
					simdStoreComponentF32ToU16(target.data[dstOff:dstOff+width*2], src.float32s[srcOff:srcOff+width], fLo[c], fHi[c], fOff[c], fBias[c], bias32[c])
				}
			}
			rem -= take
			c++
			dy = 0
		}
		return nil
	})
}

// reduction 根据有效编码参数和分量网格选择缩减级数，调用前须持有解码器锁
// 入参: size 目标参考网格尺寸
// 返回: int 分辨率缩减级数, error 参数或解码器状态错误
func (d *Decoder) reduction(size image.Point) (int, error) {
	if d.closed || d.index == nil {
		return 0, fmt.Errorf("decoder is closed")
	}
	if size.X < 0 || size.Y < 0 || (size.X == 0) != (size.Y == 0) {
		return 0, fmt.Errorf("invalid target size")
	}
	if size == (image.Point{}) || len(d.info.Palette) != 0 {
		return 0, nil
	}
	reduce := 0
	for level := 1; level <= d.index.minLevels; level++ {
		bounds := reduceBounds(d.info.Bounds, level)
		if bounds.Dx() < size.X || bounds.Dy() < size.Y {
			break
		}
		for _, component := range d.info.Components {
			if componentBounds(bounds, component).Empty() {
				return reduce, nil
			}
		}
		reduce = level
	}
	return reduce, nil
}

// makeHalfExpTable 生成不可逆系数中点重建使用的2的幂查找表
// 返回: [63]float64 查找表
func makeHalfExpTable() [63]float64 {
	var table [63]float64
	for i := range table {
		table[i] = math.Ldexp(0.5, i)
	}
	return table
}

// release 将池化借出的分量样本缓冲归还分桶池
func (s *tileSamples) release() {
	if !s.pooled {
		return
	}
	s.pooled = false
	if s.int32s != nil {
		releaseInt32Slice(s.int32s)
		s.int32s = nil
	}
	if s.float32s != nil {
		releaseFloat32Slice(s.float32s)
		s.float32s = nil
	}
	if s.integers != nil {
		releaseInt64Slice(s.integers)
		s.integers = nil
	}
	if s.floats != nil {
		releaseFloat64Slice(s.floats)
		s.floats = nil
	}
}

// canUseInt32Wavelet 严格判断可逆5/3小波与后续RCT是否在int32范围内数学零溢出
// 入参: layout 分量分区, precision 分量精度
// 返回: bool 是否可安全使用int32缓冲
func canUseInt32Wavelet(layout *componentLayout, precision uint8) bool {
	if !layout.coding.reversible || precision > 16 || layout.coding.levels > 9 {
		return false
	}
	maxPlanes := 0
	for _, resolution := range layout.resolutions {
		for _, precinct := range resolution.precincts {
			for _, band := range precinct.bands {
				for i := range band.blocks {
					block := &band.blocks[i]
					if len(block.segments) == 0 || block.segments[0].retained == 0 {
						continue
					}
					planes := int(block.bitPlanes) - int(layout.roi)
					if planes > maxPlanes {
						maxPlanes = planes
					}
				}
			}
		}
	}
	return maxPlanes+3*layout.coding.levels <= 28
}

// reconstructComponent 解码瓦片分量的各子带并复用小波工作池执行逆小波变换
// 入参: ctx 上下文, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, use32 是否使用32位样本缓冲, limits 可用资源限制, workers 并发上限, pool 可复用小波工作池
// 返回: tileSamples 分量样本, error 错误信息
func reconstructComponent(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, use32 bool, limits Limits, workers int, pool *waveletPool) (tileSamples, error) {
	if err := ctx.Err(); err != nil {
		return tileSamples{}, err
	}
	limits = limits.normalized()
	if precision < 1 || precision > 38 || (layout.coding.reversible && quant.kind != 0) {
		return tileSamples{}, FormatError("component precision or quantization")
	}
	result := tileSamples{bounds: layout.bounds}
	if layout.bounds.Empty() {
		return result, nil
	}
	count, err := checkedProduct("samples", uint64(layout.bounds.Dx()), uint64(layout.bounds.Dy()), limits.MaxSamples)
	if err != nil {
		return tileSamples{}, err
	}
	elemBytes := uint64(8)
	if use32 {
		elemBytes = 4
	}
	memory, err := checkedProduct("wavelet memory", count, elemBytes, min(limits.MaxMemoryBytes, uint64(^uint(0)>>1)))
	if err != nil {
		return tileSamples{}, err
	}
	scratchSize := uint64(max(layout.bounds.Dx(), layout.bounds.Dy())) * 2
	memory, err = checkTotal("wavelet memory", memory, scratchSize*elemBytes, limits.MaxMemoryBytes)
	if err != nil {
		return tileSamples{}, err
	}
	available := limits.MaxMemoryBytes - memory
	result.pooled = true
	if layout.coding.reversible {
		if use32 {
			result.int32s = acquireInt32Slice(int(count), true)
		} else {
			result.integers = acquireInt64Slice(int(count), true)
		}
	} else if use32 {
		result.float32s = acquireFloat32Slice(int(count), true)
	} else {
		result.floats = acquireFloat64Slice(int(count), true)
	}
	if err := loadComponentBands(ctx, source, layout, quant, precision, result, available, workers, pool); err != nil {
		result.release()
		return tileSamples{}, err
	}
	waveletBudget := available + scratchSize*elemBytes
	waveletWorkers := resolveWorkers(workers)
	if layout.coding.reversible {
		if use32 {
			err = transformWavelet53WithPool(ctx, pool, result.int32s, layout.bounds.Dx(), layout.bounds, layout.coding.levels, true, waveletBudget, waveletWorkers)
		} else {
			err = transformWavelet53WithPool(ctx, pool, result.integers, layout.bounds.Dx(), layout.bounds, layout.coding.levels, true, waveletBudget, waveletWorkers)
		}
	} else if use32 {
		err = transformWavelet97F32WithPool(ctx, pool, result.float32s, layout.bounds.Dx(), layout.bounds, layout.coding.levels, waveletBudget, waveletWorkers)
	} else {
		err = transformWavelet97WithPool(ctx, pool, result.floats, layout.bounds.Dx(), layout.bounds, layout.coding.levels, true, waveletBudget, waveletWorkers)
	}
	if err != nil {
		result.release()
		return tileSamples{}, err
	}
	return result, nil
}

// reconstructComponentsFull 合并同瓦片多分量完整重建，统一码块并发解码队列与多分量小波逆变换
// 入参: ctx Context, source 输入源, layouts 分量分区切片, quants 各分量量化参数, precisions 各分量精度, use32 各分量是否使用32位缓冲, limits 可用资源限制, workers 并发上限, pool 可复用工作池
// 返回: [4]tileSamples 各分量样本, error 错误信息
func reconstructComponentsFull(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, use32 []bool, limits Limits, workers int, pool *waveletPool) ([4]tileSamples, error) {
	var results [4]tileSamples
	if err := ctx.Err(); err != nil {
		return results, err
	}
	numComps := len(layouts)
	limits = limits.normalized()
	var counts [4]uint64
	var totalMem, maxScratch uint64
	for c := range numComps {
		if precisions[c] < 1 || precisions[c] > 38 || (layouts[c].coding.reversible && quants[c].kind != 0) {
			return results, FormatError("component precision or quantization")
		}
		results[c].bounds = layouts[c].bounds
		if layouts[c].bounds.Empty() {
			continue
		}
		n, err := checkedProduct("samples", uint64(layouts[c].bounds.Dx()), uint64(layouts[c].bounds.Dy()), limits.MaxSamples)
		if err != nil {
			return results, err
		}
		counts[c] = n
		elemBytes := uint64(8)
		if use32[c] {
			elemBytes = 4
		}
		mem, err := checkedProduct("wavelet memory", n, elemBytes, min(limits.MaxMemoryBytes, uint64(^uint(0)>>1)))
		if err != nil {
			return results, err
		}
		totalMem, err = checkTotal("wavelet memory", totalMem, mem, limits.MaxMemoryBytes)
		if err != nil {
			return results, err
		}
		scratchBytes := uint64(max(layouts[c].bounds.Dx(), layouts[c].bounds.Dy())) * 2 * elemBytes
		if scratchBytes > maxScratch {
			maxScratch = scratchBytes
		}
	}
	needed, err := checkTotal("wavelet memory", totalMem, maxScratch, limits.MaxMemoryBytes)
	if err != nil {
		return results, err
	}
	if totalMem >= limits.MaxMemoryBytes {
		return results, &LimitError{Resource: "tile samples", Limit: limits.MaxMemoryBytes, Required: totalMem + 1}
	}
	available := limits.MaxMemoryBytes - needed
	releaseAll := func() {
		for c := range numComps {
			results[c].release()
		}
	}
	for c := range numComps {
		if counts[c] == 0 {
			continue
		}
		results[c].pooled = true
		if layouts[c].coding.reversible {
			if use32[c] {
				results[c].int32s = acquireInt32Slice(int(counts[c]), true)
			} else {
				results[c].integers = acquireInt64Slice(int(counts[c]), true)
			}
		} else if use32[c] {
			results[c].float32s = acquireFloat32Slice(int(counts[c]), true)
		} else {
			results[c].floats = acquireFloat64Slice(int(counts[c]), true)
		}
	}
	if err := loadComponentsBands(ctx, source, layouts, quants, precisions, results[:numComps], available, workers, pool); err != nil {
		releaseAll()
		return [4]tileSamples{}, err
	}
	waveletBudget := available + maxScratch
	waveletWorkers := resolveWorkers(workers)
	if err := transformComponentsWavelet(ctx, pool, layouts, use32, results[:numComps], waveletBudget, waveletWorkers); err != nil {
		releaseAll()
		return [4]tileSamples{}, err
	}
	return results, nil
}

// loadComponentsBands 将多分量全部非空码块合并为单一平坦并发队列，单次工作池调度无锁解码写回
// 入参: ctx Context, source 输入源, layouts 各分量分区, quants 各分量量化参数, precisions 各分量精度, results 各分量系数缓冲, memory 可用内存, workers 并发上限, pool 持久化工作池，可为nil
// 返回: error 错误信息
func loadComponentsBands(ctx context.Context, source *inputSource, layouts []componentLayout, quants []quantization, precisions []uint8, results []tileSamples, memory uint64, workers int, pool *waveletPool) error {
	var work decodeWork
	totalBlocks := 0
	var metas [4]compBandMeta
	for c := range layouts {
		layout := &layouts[c]
		metas[c] = compBandMeta{
			stride:     layout.bounds.Dx(),
			reversible: layout.coding.reversible,
			style:      layout.coding.style,
			roi:        layout.roi,
		}
		if layout.bounds.Empty() {
			continue
		}
		for _, resolution := range layout.resolutions {
			for _, precinct := range resolution.precincts {
				for _, band := range precinct.bands {
					totalBlocks += len(band.blocks)
				}
			}
		}
	}
	if totalBlocks == 0 {
		return ctx.Err()
	}
	tasks := acquireBlockTasks(totalBlocks)
	defer func() { releaseBlockTasks(tasks) }()
	for c := range layouts {
		layout := &layouts[c]
		if layout.bounds.Empty() {
			continue
		}
		quant := quants[c]
		precision := precisions[c]
		for level, resolution := range layout.resolutions {
			low := reduceBounds(layout.bounds, layout.coding.levels-level+1)
			for _, precinct := range resolution.precincts {
				for _, band := range precinct.bands {
					index := 0
					if level > 0 {
						index = 3*(level-1) + int(band.orientation)
					}
					step, err := quant.step(index, layout.coding.levels)
					if err != nil {
						return err
					}
					scale := quantizationScale(precision, band.orientation, step)
					xOffset, yOffset := 0, 0
					if band.orientation&1 != 0 {
						xOffset = low.Dx()
					}
					if band.orientation&2 != 0 {
						yOffset = low.Dy()
					}
					bandPrec := band.maxPlanes - int(layout.roi)
					for i := range band.blocks {
						if i&63 == 63 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						block := &band.blocks[i]
						if len(block.segments) == 0 || block.segments[0].retained == 0 {
							continue
						}
						need, err := work.add(source, block, memory)
						if err != nil {
							return err
						}
						tasks = append(tasks, blockTask{
							block:       block,
							bandBounds:  band.bounds,
							xOffset:     xOffset,
							yOffset:     yOffset,
							orientation: band.orientation,
							comp:        uint16(c),
							precision:   bandPrec,
							scale:       scale,
							memory:      need,
						})
					}
				}
			}
		}
	}
	if len(tasks) == 0 {
		return ctx.Err()
	}
	return work.runTasksWithPool(ctx, pool, workers, memory, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		c := int(task.comp)
		meta := &metas[c]
		decoded, err := decodePacketBlockWithScratch(wctx, source, task.block, task.orientation, meta.style, meta.roi, task.precision, task.memory, scratch, reuseBlock)
		if err != nil {
			return err
		}
		storeBlockCoefficients(decoded, task.block.bounds, task.bandBounds, task.xOffset, task.yOffset, meta.stride, meta.reversible, task.scale, results[c])
		return nil
	})
}

// transformComponentsWavelet 按同构分组批处理多分量逆小波变换，共享单份工作缓冲并减少同步屏障
// 入参: ctx Context, pool 持久化工作池，可为nil, layouts 各分量分区, use32 各分量是否使用32位缓冲, results 各分量系数缓冲, budget 可用工作内存, workers 并发上限
// 返回: error 错误信息
func transformComponentsWavelet(ctx context.Context, pool *waveletPool, layouts []componentLayout, use32 []bool, results []tileSamples, budget uint64, workers int) error {
	numComps := len(layouts)
	var done [4]bool
	for c := range numComps {
		if done[c] || layouts[c].bounds.Empty() || layouts[c].coding.levels == 0 {
			continue
		}
		done[c] = true
		var group [4]int
		group[0] = c
		gn := 1
		for k := c + 1; k < numComps; k++ {
			if done[k] {
				continue
			}
			if layouts[k].bounds == layouts[c].bounds && layouts[k].coding.levels == layouts[c].coding.levels &&
				layouts[k].coding.reversible == layouts[c].coding.reversible && use32[k] == use32[c] {
				done[k] = true
				group[gn] = k
				gn++
			}
		}
		bounds := layouts[c].bounds
		stride := bounds.Dx()
		levels := layouts[c].coding.levels
		if layouts[c].coding.reversible {
			if use32[c] {
				var planes [4][]int32
				for i := range gn {
					planes[i] = results[group[i]].int32s
				}
				if err := transformWavelet53MultiWithPool(ctx, pool, planes[:gn], stride, bounds, levels, budget, workers); err != nil {
					return err
				}
				continue
			}
			var planes [4][]int64
			for i := range gn {
				planes[i] = results[group[i]].integers
			}
			if err := transformWavelet53MultiWithPool(ctx, pool, planes[:gn], stride, bounds, levels, budget, workers); err != nil {
				return err
			}
			continue
		}
		if use32[c] {
			var planes [4][]float32
			for i := range gn {
				planes[i] = results[group[i]].float32s
			}
			if err := transformWavelet97F32MultiWithPool(ctx, pool, planes[:gn], stride, bounds, levels, budget, workers); err != nil {
				return err
			}
			continue
		}
		var planes [4][]float64
		for i := range gn {
			planes[i] = results[group[i]].floats
		}
		if err := transformWavelet97MultiWithPool(ctx, pool, planes[:gn], stride, bounds, levels, budget, workers); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// loadComponentBands 单次收集平坦码块任务并复用持久化工作池并行解码写回系数缓冲
// 入参: ctx Context, source 输入源, layout 分量分区, quant 量化参数, precision 分量精度, result 系数缓冲, memory 可用内存, workers 并发上限, pool 持久化工作池，可为nil
// 返回: error 错误信息
func loadComponentBands(ctx context.Context, source *inputSource, layout *componentLayout, quant quantization, precision uint8, result tileSamples, memory uint64, workers int, pool *waveletPool) error {
	var work decodeWork
	totalBlocks := 0
	for _, resolution := range layout.resolutions {
		for _, precinct := range resolution.precincts {
			for _, band := range precinct.bands {
				totalBlocks += len(band.blocks)
			}
		}
	}
	if totalBlocks == 0 {
		return ctx.Err()
	}
	tasks := acquireBlockTasks(totalBlocks)
	defer func() { releaseBlockTasks(tasks) }()
	for level, resolution := range layout.resolutions {
		low := reduceBounds(layout.bounds, layout.coding.levels-level+1)
		for _, precinct := range resolution.precincts {
			for _, band := range precinct.bands {
				index := 0
				if level > 0 {
					index = 3*(level-1) + int(band.orientation)
				}
				step, err := quant.step(index, layout.coding.levels)
				if err != nil {
					return err
				}
				scale := quantizationScale(precision, band.orientation, step)
				xOffset, yOffset := 0, 0
				if band.orientation&1 != 0 {
					xOffset = low.Dx()
				}
				if band.orientation&2 != 0 {
					yOffset = low.Dy()
				}
				bandPrec := band.maxPlanes - int(layout.roi)
				for i := range band.blocks {
					if i&63 == 63 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					block := &band.blocks[i]
					if len(block.segments) == 0 || block.segments[0].retained == 0 {
						continue
					}
					need, err := work.add(source, block, memory)
					if err != nil {
						return err
					}
					tasks = append(tasks, blockTask{
						block:       block,
						bandBounds:  band.bounds,
						xOffset:     xOffset,
						yOffset:     yOffset,
						orientation: band.orientation,
						precision:   bandPrec,
						scale:       scale,
						memory:      need,
					})
				}
			}
		}
	}
	if len(tasks) == 0 {
		return ctx.Err()
	}
	stride := layout.bounds.Dx()
	reversible := layout.coding.reversible
	style := layout.coding.style
	roi := layout.roi
	return work.runTasksWithPool(ctx, pool, workers, memory, func(wctx context.Context, idx int, scratch *blockScratch, reuseBlock bool) error {
		task := &tasks[idx]
		decoded, err := decodePacketBlockWithScratch(wctx, source, task.block, task.orientation, style, roi, task.precision, task.memory, scratch, reuseBlock)
		if err != nil {
			return err
		}
		storeBlockCoefficients(decoded, task.block.bounds, task.bandBounds, task.xOffset, task.yOffset, stride, reversible, task.scale, result)
		return nil
	})
}

// storeBlockCoefficients 按行位图与条带列优先状态字聚合跳过零系数，将非零码块系数写回已清零的瓦片分量样本缓冲
// 入参: decoded 已解码码块, blockBounds 码块边界, bandBounds 子带边界, xOffset 子带水平偏移, yOffset 子带垂直偏移, stride 分量行跨度, reversible 是否可逆变换, scale 不可逆量化步长, result 目标样本缓冲
func storeBlockCoefficients(decoded *codeBlock, blockBounds, bandBounds image.Rectangle, xOffset, yOffset, stride int, reversible bool, scale float64, result tileSamples) {
	if !decoded.hasSig {
		return
	}
	bw, bh := blockBounds.Dx(), blockBounds.Dy()
	if bw == 0 || bh == 0 {
		return
	}
	dstBaseX := blockBounds.Min.X - bandBounds.Min.X + xOffset
	dstBaseY := blockBounds.Min.Y - bandBounds.Min.Y + yOffset
	if decoded.useColStates {
		if reversible {
			if result.int32s != nil {
				if decoded.use32 {
					storeBlockCoefficientsI32U32Col(decoded, bw, bh, dstBaseX, dstBaseY, stride, result.int32s)
					return
				}
				storeBlockCoefficientsI32U64Col(decoded, bw, bh, dstBaseX, dstBaseY, stride, result.int32s)
				return
			}
			storeBlockCoefficientsI64Col(decoded, bw, bh, dstBaseX, dstBaseY, stride, result.integers)
			return
		}
		if result.float32s != nil {
			if decoded.use32 {
				storeBlockCoefficientsF32U32Col(decoded, bw, bh, dstBaseX, dstBaseY, stride, scale, result.float32s)
				return
			}
			storeBlockCoefficientsF32U64Col(decoded, bw, bh, dstBaseX, dstBaseY, stride, scale, result.float32s)
			return
		}
		storeBlockCoefficientsF64Col(decoded, bw, bh, dstBaseX, dstBaseY, stride, scale, result.floats)
		return
	}
	if reversible {
		if result.int32s != nil {
			if decoded.use32 {
				storeBlockCoefficientsI32U32(decoded, bw, bh, dstBaseX, dstBaseY, stride, result.int32s)
				return
			}
			storeBlockCoefficientsI32U64(decoded, bw, bh, dstBaseX, dstBaseY, stride, result.int32s)
			return
		}
		storeBlockCoefficientsI64(decoded, bw, bh, dstBaseX, dstBaseY, stride, result.integers)
		return
	}
	if result.float32s != nil {
		if decoded.use32 {
			storeBlockCoefficientsF32U32(decoded, bw, bh, dstBaseX, dstBaseY, stride, scale, result.float32s)
			return
		}
		storeBlockCoefficientsF32U64(decoded, bw, bh, dstBaseX, dstBaseY, stride, scale, result.float32s)
		return
	}
	storeBlockCoefficientsF64(decoded, bw, bh, dstBaseX, dstBaseY, stride, scale, result.floats)
}

// storeBlockCoefficientsI32U32Col 直读列打包状态并将32位幅度无损系数写回int32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, dst 目标样本切片
func storeBlockCoefficientsI32U32Col(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, dst []int32) {
	colStates, mag32, lowest := decoded.colStates, decoded.mag32, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	var midBit32 uint32
	if uniformLow && decoded.commonLow > 0 {
		midBit32 = uint32(1) << (decoded.commonLow - 1)
	}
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
			dst0 := (dstBaseY+y)*stride + dstBaseX
			if uniformLow && rem == 4 && bw >= 4 && int(decoded.stripeUnsig[sIdx&255]) <= bw*3 {
				simdStoreStripeI32U32Col(cols, mag32[mStripe0:mStripe0+(bw<<2)], dst[dst0:dst0+bw], dst[dst0+stride:dst0+stride+bw], dst[dst0+stride*2:dst0+stride*2+bw], dst[dst0+stride*3:dst0+stride*3+bw], midBit32)
				continue
			}
			dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
			if uniformLow {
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
						if v := mag32[mCol+r]; v != 0 {
							val := int32(v | midBit32)
							neg := -int32((negBits >> uint(r)) & 1)
							dst[dOff[r]+cx] = (val ^ neg) - neg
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
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsI32U64Col 直读列打包状态并将64位幅度无损系数写回int32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, dst 目标样本切片
func storeBlockCoefficientsI32U64Col(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, dst []int32) {
	colStates, mag64, lowest := decoded.colStates, decoded.magnitude, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	var midBit64 uint64
	if uniformLow && decoded.commonLow > 0 {
		midBit64 = uint64(1) << (decoded.commonLow - 1)
	}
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
			dst0 := (dstBaseY+y)*stride + dstBaseX
			dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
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
					if v := mag64[mi]; v != 0 {
						if uniformLow {
							v |= midBit64
						} else if low := lowest[mi]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int32(v)
						neg := -int32((negBits >> uint(r)) & 1)
						dst[dOff[r]+cx] = (val ^ neg) - neg
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsI64Col 直读列打包状态并将无损系数写回int64瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, dst 目标样本切片
func storeBlockCoefficientsI64Col(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, dst []int64) {
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	var midBit64 uint64
	if uniformLow && decoded.commonLow > 0 {
		midBit64 = uint64(1) << (decoded.commonLow - 1)
	}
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
			dst0 := (dstBaseY+y)*stride + dstBaseX
			dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
			if decoded.use32 {
				mag32 := decoded.mag32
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
						if v := uint64(mag32[mi]); v != 0 {
							if uniformLow {
								v |= midBit64
							} else if low := lowest[mi]; low > 0 {
								v |= uint64(1) << (low - 1)
							}
							val := int64(v)
							neg := -int64((negBits >> uint(r)) & 1)
							dst[dOff[r]+cx] = (val ^ neg) - neg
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
				mCol := mStripe0 + (cx << 2)
				for sig != 0 {
					r := bits.TrailingZeros32(sig)
					sig &= sig - 1
					mi := mCol + r
					if v := mag64[mi]; v != 0 {
						if uniformLow {
							v |= midBit64
						} else if low := lowest[mi]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int64(v)
						neg := -int64((negBits >> uint(r)) & 1)
						dst[dOff[r]+cx] = (val ^ neg) - neg
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsF32U32Col 直读列打包状态并将32位幅度反量化系数写回float32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, scale 量化步长, dst 目标样本切片
func storeBlockCoefficientsF32U32Col(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, scale float64, dst []float32) {
	colStates, mag32, lowest := decoded.colStates, decoded.mag32, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	commonHalf := halfExpTable[decoded.commonLow]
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
			dst0 := (dstBaseY+y)*stride + dstBaseX
			if uniformLow && rem == 4 && bw >= 4 && int(decoded.stripeUnsig[sIdx&255]) <= bw*3 {
				simdDequantStripeF32U32Col(cols, mag32[mStripe0:mStripe0+(bw<<2)], dst[dst0:dst0+bw], dst[dst0+stride:dst0+stride+bw], dst[dst0+stride*2:dst0+stride*2+bw], dst[dst0+stride*3:dst0+stride*3+bw], commonHalf, scale)
				continue
			}
			dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
			if uniformLow {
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
						if v := mag32[mCol+r]; v != 0 {
							val := float32((float64(v) + commonHalf) * scale)
							dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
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
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsF32U64Col 直读列打包状态并将64位幅度反量化系数写回float32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, scale 量化步长, dst 目标样本切片
func storeBlockCoefficientsF32U64Col(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, scale float64, dst []float32) {
	colStates, mag64, lowest := decoded.colStates, decoded.magnitude, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	commonHalf := halfExpTable[decoded.commonLow]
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
			dst0 := (dstBaseY+y)*stride + dstBaseX
			dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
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
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						}
						val := float32((float64(v) + half) * scale)
						dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsF64Col 直读列打包状态并将反量化系数写回float64瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, scale 量化步长, dst 目标样本切片
func storeBlockCoefficientsF64Col(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, scale float64, dst []float64) {
	colStates, lowest := decoded.colStates, decoded.lowest
	colStride := decoded.colStride
	uniformLow := decoded.uniformLow
	commonHalf := halfExpTable[decoded.commonLow]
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
			dst0 := (dstBaseY+y)*stride + dstBaseX
			if decoded.use32 {
				mag32 := decoded.mag32
				if uniformLow && rem == 4 && bw >= 2 && int(decoded.stripeUnsig[sIdx&255]) <= bw*3 {
					simdDequantStripeF64U32Col(cols, mag32[mStripe0:mStripe0+(bw<<2)], dst[dst0:dst0+bw], dst[dst0+stride:dst0+stride+bw], dst[dst0+stride*2:dst0+stride*2+bw], dst[dst0+stride*3:dst0+stride*3+bw], commonHalf, scale)
					continue
				}
				dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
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
							half := commonHalf
							if !uniformLow {
								half = halfExpTable[lowest[mi]]
							}
							val := (float64(v) + half) * scale
							dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
						}
					}
				}
				continue
			}
			dOff := [4]int{dst0, dst0 + stride, dst0 + stride*2, dst0 + stride*3}
			mag64 := decoded.magnitude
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
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						}
						val := (float64(v) + half) * scale
						dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsI32U32 按4行条带SIMD收集显著状态字并将32位幅度无损系数写回int32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, dst 目标样本切片
func storeBlockCoefficientsI32U32(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, dst []int32) {
	states, mag32, lowest := decoded.states, decoded.mag32, decoded.lowest
	stripeStride := decoded.stripeStride
	uniformLow := decoded.uniformLow
	var midBit32 uint32
	if uniformLow && decoded.commonLow > 0 {
		midBit32 = uint32(1) << (decoded.commonLow - 1)
	}
	var hits [256]uint16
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
			sBase := sIdx*stripeStride + 4
			src0 := y * bw
			dst0 := (dstBaseY+y)*stride + dstBaseX
			for x0 := 0; x0 < bw; x0 += 64 {
				chunk := min(64, bw-x0)
				n := simdCollectSigNegU16(states[sBase+x0*4:sBase+(x0+chunk)*4], hits[:])
				if n == 0 {
					continue
				}
				mOff := [4]int{src0 + x0, src0 + bw + x0, src0 + bw*2 + x0, src0 + bw*3 + x0}
				dOff := [4]int{dst0 + x0, dst0 + stride + x0, dst0 + stride*2 + x0, dst0 + stride*3 + x0}
				if uniformLow {
					if rem == 4 {
						for _, h := range hits[:n] {
							cx := int(h&0xff) >> 2
							r := int(h & 3)
							if v := mag32[mOff[r]+cx]; v != 0 {
								val := int32(v | midBit32)
								neg := -int32(h >> 15)
								dst[dOff[r]+cx] = (val ^ neg) - neg
							}
						}
						continue
					}
					for _, h := range hits[:n] {
						r := int(h & 3)
						if r >= rem {
							continue
						}
						cx := int(h&0xff) >> 2
						if v := mag32[mOff[r]+cx]; v != 0 {
							val := int32(v | midBit32)
							neg := -int32(h >> 15)
							dst[dOff[r]+cx] = (val ^ neg) - neg
						}
					}
					continue
				}
				if rem == 4 {
					for _, h := range hits[:n] {
						cx := int(h&0xff) >> 2
						r := int(h & 3)
						mi := mOff[r] + cx
						if v := mag32[mi]; v != 0 {
							if low := lowest[mi]; low > 0 {
								v |= uint32(1) << (low - 1)
							}
							val := int32(v)
							neg := -int32(h >> 15)
							dst[dOff[r]+cx] = (val ^ neg) - neg
						}
					}
					continue
				}
				for _, h := range hits[:n] {
					r := int(h & 3)
					if r >= rem {
						continue
					}
					cx := int(h&0xff) >> 2
					mi := mOff[r] + cx
					if v := mag32[mi]; v != 0 {
						if low := lowest[mi]; low > 0 {
							v |= uint32(1) << (low - 1)
						}
						val := int32(v)
						neg := -int32(h >> 15)
						dst[dOff[r]+cx] = (val ^ neg) - neg
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsI32U64 将64位幅度无损系数写回int32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, dst 目标样本切片
func storeBlockCoefficientsI32U64(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, dst []int32) {
	states, mag64, lowest := decoded.states, decoded.magnitude, decoded.lowest
	stripeStride := decoded.stripeStride
	uniformLow := decoded.uniformLow
	var midBit64 uint64
	if uniformLow && decoded.commonLow > 0 {
		midBit64 = uint64(1) << (decoded.commonLow - 1)
	}
	var hits [256]uint16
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
			sBase := sIdx*stripeStride + 4
			src0 := y * bw
			dst0 := (dstBaseY+y)*stride + dstBaseX
			for x0 := 0; x0 < bw; x0 += 64 {
				chunk := min(64, bw-x0)
				n := simdCollectSigNegU16(states[sBase+x0*4:sBase+(x0+chunk)*4], hits[:])
				if n == 0 {
					continue
				}
				mOff := [4]int{src0 + x0, src0 + bw + x0, src0 + bw*2 + x0, src0 + bw*3 + x0}
				dOff := [4]int{dst0 + x0, dst0 + stride + x0, dst0 + stride*2 + x0, dst0 + stride*3 + x0}
				for _, h := range hits[:n] {
					r := int(h & 3)
					if r >= rem {
						continue
					}
					cx := int(h&0xff) >> 2
					mi := mOff[r] + cx
					if v := mag64[mi]; v != 0 {
						if uniformLow {
							v |= midBit64
						} else if low := lowest[mi]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int32(v)
						neg := -int32(h >> 15)
						dst[dOff[r]+cx] = (val ^ neg) - neg
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsI64 按4行条带SIMD收集显著状态字并将无损系数写回int64瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, dst 目标样本切片
func storeBlockCoefficientsI64(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, dst []int64) {
	states, lowest := decoded.states, decoded.lowest
	stripeStride := decoded.stripeStride
	uniformLow := decoded.uniformLow
	var midBit64 uint64
	if uniformLow && decoded.commonLow > 0 {
		midBit64 = uint64(1) << (decoded.commonLow - 1)
	}
	var hits [256]uint16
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
			sBase := sIdx*stripeStride + 4
			src0 := y * bw
			dst0 := (dstBaseY+y)*stride + dstBaseX
			for x0 := 0; x0 < bw; x0 += 64 {
				chunk := min(64, bw-x0)
				n := simdCollectSigNegU16(states[sBase+x0*4:sBase+(x0+chunk)*4], hits[:])
				if n == 0 {
					continue
				}
				mOff := [4]int{src0 + x0, src0 + bw + x0, src0 + bw*2 + x0, src0 + bw*3 + x0}
				dOff := [4]int{dst0 + x0, dst0 + stride + x0, dst0 + stride*2 + x0, dst0 + stride*3 + x0}
				if decoded.use32 {
					mag32 := decoded.mag32
					for _, h := range hits[:n] {
						r := int(h & 3)
						if r >= rem {
							continue
						}
						cx := int(h&0xff) >> 2
						mi := mOff[r] + cx
						if v := uint64(mag32[mi]); v != 0 {
							if uniformLow {
								v |= midBit64
							} else if low := lowest[mi]; low > 0 {
								v |= uint64(1) << (low - 1)
							}
							val := int64(v)
							neg := -int64(h >> 15)
							dst[dOff[r]+cx] = (val ^ neg) - neg
						}
					}
					continue
				}
				mag64 := decoded.magnitude
				for _, h := range hits[:n] {
					r := int(h & 3)
					if r >= rem {
						continue
					}
					cx := int(h&0xff) >> 2
					mi := mOff[r] + cx
					if v := mag64[mi]; v != 0 {
						if uniformLow {
							v |= midBit64
						} else if low := lowest[mi]; low > 0 {
							v |= uint64(1) << (low - 1)
						}
						val := int64(v)
						neg := -int64(h >> 15)
						dst[dOff[r]+cx] = (val ^ neg) - neg
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsF32U32 按4行条带SIMD收集显著状态字并将32位幅度反量化系数写回float32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, scale 量化步长, dst 目标样本切片
func storeBlockCoefficientsF32U32(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, scale float64, dst []float32) {
	states, mag32, lowest := decoded.states, decoded.mag32, decoded.lowest
	stripeStride := decoded.stripeStride
	uniformLow := decoded.uniformLow
	commonHalf := halfExpTable[decoded.commonLow]
	var hits [256]uint16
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
			sBase := sIdx*stripeStride + 4
			src0 := y * bw
			dst0 := (dstBaseY+y)*stride + dstBaseX
			for x0 := 0; x0 < bw; x0 += 64 {
				chunk := min(64, bw-x0)
				n := simdCollectSigNegU16(states[sBase+x0*4:sBase+(x0+chunk)*4], hits[:])
				if n == 0 {
					continue
				}
				mOff := [4]int{src0 + x0, src0 + bw + x0, src0 + bw*2 + x0, src0 + bw*3 + x0}
				dOff := [4]int{dst0 + x0, dst0 + stride + x0, dst0 + stride*2 + x0, dst0 + stride*3 + x0}
				if uniformLow {
					if rem == 4 {
						for _, h := range hits[:n] {
							cx := int(h&0xff) >> 2
							r := int(h & 3)
							if v := mag32[mOff[r]+cx]; v != 0 {
								val := float32((float64(v) + commonHalf) * scale)
								dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (uint32(h&0x8000) << 16))
							}
						}
						continue
					}
					for _, h := range hits[:n] {
						r := int(h & 3)
						if r >= rem {
							continue
						}
						cx := int(h&0xff) >> 2
						if v := mag32[mOff[r]+cx]; v != 0 {
							val := float32((float64(v) + commonHalf) * scale)
							dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (uint32(h&0x8000) << 16))
						}
					}
					continue
				}
				if rem == 4 {
					for _, h := range hits[:n] {
						cx := int(h&0xff) >> 2
						r := int(h & 3)
						mi := mOff[r] + cx
						if v := mag32[mi]; v != 0 {
							val := float32((float64(v) + halfExpTable[lowest[mi]]) * scale)
							dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (uint32(h&0x8000) << 16))
						}
					}
					continue
				}
				for _, h := range hits[:n] {
					r := int(h & 3)
					if r >= rem {
						continue
					}
					cx := int(h&0xff) >> 2
					mi := mOff[r] + cx
					if v := mag32[mi]; v != 0 {
						val := float32((float64(v) + halfExpTable[lowest[mi]]) * scale)
						dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (uint32(h&0x8000) << 16))
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsF32U64 将64位幅度反量化系数写回float32瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, scale 量化步长, dst 目标样本切片
func storeBlockCoefficientsF32U64(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, scale float64, dst []float32) {
	states, mag64, lowest := decoded.states, decoded.magnitude, decoded.lowest
	stripeStride := decoded.stripeStride
	uniformLow := decoded.uniformLow
	commonHalf := halfExpTable[decoded.commonLow]
	var hits [256]uint16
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
			sBase := sIdx*stripeStride + 4
			src0 := y * bw
			dst0 := (dstBaseY+y)*stride + dstBaseX
			for x0 := 0; x0 < bw; x0 += 64 {
				chunk := min(64, bw-x0)
				n := simdCollectSigNegU16(states[sBase+x0*4:sBase+(x0+chunk)*4], hits[:])
				if n == 0 {
					continue
				}
				mOff := [4]int{src0 + x0, src0 + bw + x0, src0 + bw*2 + x0, src0 + bw*3 + x0}
				dOff := [4]int{dst0 + x0, dst0 + stride + x0, dst0 + stride*2 + x0, dst0 + stride*3 + x0}
				for _, h := range hits[:n] {
					r := int(h & 3)
					if r >= rem {
						continue
					}
					cx := int(h&0xff) >> 2
					mi := mOff[r] + cx
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						}
						val := float32((float64(v) + half) * scale)
						dst[dOff[r]+cx] = math.Float32frombits(math.Float32bits(val) ^ (uint32(h&0x8000) << 16))
					}
				}
			}
		}
	}
}

// storeBlockCoefficientsF64 按4行条带SIMD收集显著状态字并将反量化系数写回float64瓦片缓冲
// 入参: decoded 已解码码块, bw 码块宽, bh 码块高, dstBaseX 目标起始横坐标, dstBaseY 目标起始纵坐标, stride 目标行跨度, scale 量化步长, dst 目标样本切片
func storeBlockCoefficientsF64(decoded *codeBlock, bw, bh, dstBaseX, dstBaseY, stride int, scale float64, dst []float64) {
	states, lowest := decoded.states, decoded.lowest
	stripeStride := decoded.stripeStride
	uniformLow := decoded.uniformLow
	commonHalf := halfExpTable[decoded.commonLow]
	var hits [256]uint16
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
			sBase := sIdx*stripeStride + 4
			src0 := y * bw
			dst0 := (dstBaseY+y)*stride + dstBaseX
			for x0 := 0; x0 < bw; x0 += 64 {
				chunk := min(64, bw-x0)
				n := simdCollectSigNegU16(states[sBase+x0*4:sBase+(x0+chunk)*4], hits[:])
				if n == 0 {
					continue
				}
				mOff := [4]int{src0 + x0, src0 + bw + x0, src0 + bw*2 + x0, src0 + bw*3 + x0}
				dOff := [4]int{dst0 + x0, dst0 + stride + x0, dst0 + stride*2 + x0, dst0 + stride*3 + x0}
				if decoded.use32 {
					mag32 := decoded.mag32
					for _, h := range hits[:n] {
						r := int(h & 3)
						if r >= rem {
							continue
						}
						cx := int(h&0xff) >> 2
						mi := mOff[r] + cx
						if v := mag32[mi]; v != 0 {
							half := commonHalf
							if !uniformLow {
								half = halfExpTable[lowest[mi]]
							}
							val := (float64(v) + half) * scale
							dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64(h&0x8000) << 48))
						}
					}
					continue
				}
				mag64 := decoded.magnitude
				for _, h := range hits[:n] {
					r := int(h & 3)
					if r >= rem {
						continue
					}
					cx := int(h&0xff) >> 2
					mi := mOff[r] + cx
					if v := mag64[mi]; v != 0 {
						half := commonHalf
						if !uniformLow {
							half = halfExpTable[lowest[mi]]
						}
						val := (float64(v) + half) * scale
						dst[dOff[r]+cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64(h&0x8000) << 48))
					}
				}
			}
		}
	}
}
