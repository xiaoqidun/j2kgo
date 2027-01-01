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
	"errors"
	"image"
	"io"
	"math"
	"math/bits"
	"slices"
	"sync"
	"sync/atomic"
)

// cachedBlockEntryOverhead 单个缓存码块条目含映射与侵入式链表开销的估算字节数
const cachedBlockEntryOverhead uint64 = 120

// inputRange 记录输入数据的起始偏移和长度
type inputRange struct {
	offset int64
	length int64
}

// packetPartArena 为单瓦片多质量层码字区间提供连续分块分配，消除零碎小切片
type packetPartArena struct {
	slab       []inputRange
	initialCap int
}

// packetSegment 保存跨质量层的同一编码段
type packetSegment struct {
	passes     int32
	retained   int32
	parts      []inputRange
	inlinePart [1]inputRange
}

// packetBlock 保存码块的数据包状态、输入位置及编码平坦索引
type packetBlock struct {
	bounds         image.Rectangle
	lengthBits     int
	bitPlanes      int32
	passes         int32
	retainedPasses int32
	encodeIndex    int32
	segments       []packetSegment
	inlineSeg      [1]packetSegment
	budget         *layoutBudget
	discard        bool
}

// packetBand 保存区域内单个子带的码块及标签树
type packetBand struct {
	orientation bandOrientation
	bounds      image.Rectangle
	maxPlanes   int
	blocks      []packetBlock
	inclusion   *tagTree
	zeroPlanes  *tagTree
}

// packetContribution 描述当前数据包中一个编码段的新增数据
type packetContribution struct {
	block   *packetBlock
	segment int
	passes  int
	length  uint64
}

// packetLengthTable 保存数据包长度标记的编号及输入区间
type packetLengthTable map[byte]inputRange

// packetLengthReader 按区间顺序读取数据包长度，不复制原始长度表
type packetLengthReader struct {
	ranges        []inputRange
	index         int
	position, end int64
	buffer        *packetLengthBuffer
}

// packetLengthBuffer 缓存长度表的连续字节，允许读取器副本复用
type packetLengthBuffer struct {
	data   [256]byte
	offset int64
	count  int
}

// packetProbeState 保存预读前的区域状态，预读结束后恢复
type packetProbeState struct {
	bands []packetBand
	layer int
}

// packedHeaders 按标记顺序读取集中包头，不复制压缩数据
type packedHeaders struct {
	ctx       context.Context
	source    *inputSource
	ranges    []inputRange
	index     int
	remaining int64
	current   packetByteReader
}

// progressionVolume 描述渐进顺序及其覆盖的分量、分辨率和质量层范围
type progressionVolume struct {
	order                          Progression
	componentStart, componentEnd   int
	resolutionStart, resolutionEnd int
	layerEnd                       int
}

// packetAddress 标识一个数据包所属的区域与质量层
type packetAddress struct {
	component, resolution, precinct, layer int
	area                                   *precinctLayout
}

// tagNode 标签树节点及渐进查询状态
type tagNode struct {
	parent int
	value  uint32
	low    uint32
	known  bool
}

// tagTree 记录码块首次出现的质量层或前导零位平面数
type tagTree struct {
	nodes  []tagNode
	leaves int
}

// cachedBlock 保存区域解码复用的已解码码块系数快照及侵入式LRU链表节点
type cachedBlock struct {
	key      *packetBlock
	prev     *cachedBlock
	next     *cachedBlock
	level    int
	allZero  bool
	refs     atomic.Int32
	int32s   []int32
	float32s []float32
	int64s   []int64
	floats   []float64
	bytes    uint64
}

// lruList 按分辨率级分桶维护的侵入式双向LRU链表
type lruList struct {
	head  *cachedBlock
	tail  *cachedBlock
	bytes uint64
}

// regionBlockCache 为区域重建缓存共享的低频码块，按分辨率级分桶O(1)淘汰并受字节上限严格约束
type regionBlockCache struct {
	mu           sync.Mutex
	entries      map[*packetBlock]*cachedBlock
	levels       [33]lruList
	nonEmptyMask uint64
	used         uint64
	limit        uint64
}

// packetStreamCursor 描述多路归并渐进迭代器的单个分量分辨率游标
type packetStreamCursor struct {
	component  int
	resolution int
	precinct   int
	precincts  []precinctLayout
}

// tileCache 保存区域读取的瓦片索引及建立索引时的预算
type tileCache struct {
	index  int
	budget uint64
	tile   *tileDecoding
}

// readPacketHeader 解析数据包头并原地追加到复用贡献切片，码字仍留在输入源中
// 入参: ctx Context, r 位流, bands 子带, layer 质量层, style 码块方式, dst 复用贡献切片
// 返回: []packetContribution 各编码段的新增数据描述, error 错误信息
func readPacketHeader(ctx context.Context, r *packetBits, bands []packetBand, layer int, style CodeBlockStyle, dst []packetContribution) ([]packetContribution, error) {
	result := dst[:0]
	if layer < 0 || layer >= 65535 {
		return result, FormatError("packet layer index")
	}
	present, err := r.bit()
	if err != nil {
		return result, err
	}
	if present != 0 {
		for i := range bands {
			band := &bands[i]
			for j := range band.blocks {
				if j&63 == 63 {
					if err := ctx.Err(); err != nil {
						return result, err
					}
				}
				block := &band.blocks[j]
				included := false
				if block.passes == 0 {
					included, err = band.inclusion.decode(r, j, uint32(layer+1))
				} else {
					var value uint8
					value, err = r.bit()
					included = value != 0
				}
				if err != nil {
					return result, err
				}
				if !included {
					continue
				}
				if block.passes == 0 {
					if err := readBlockPlanes(r, band, j); err != nil {
						return result, err
					}
				}
				result, err = readBlockContribution(ctx, r, block, style, result)
				if err != nil {
					return result, err
				}
			}
		}
	}
	if err := r.align(); err != nil {
		return result, err
	}
	return result, nil
}

// readBlockPlanes 单趟解析首次出现的码块前导零位平面数
// 入参: r 位流, band 子带, index 码块序号
// 返回: error 错误信息
func readBlockPlanes(r *packetBits, band *packetBand, index int) error {
	if band.maxPlanes < 1 || band.maxPlanes > 292 {
		return UnsupportedError("code-block coefficient precision")
	}
	missing, ok, err := band.zeroPlanes.decodeValue(r, index, uint32(band.maxPlanes))
	if err != nil {
		return err
	}
	if !ok {
		return FormatError("code-block has no coded bitplanes")
	}
	band.blocks[index].bitPlanes = int32(band.maxPlanes - int(missing))
	band.blocks[index].lengthBits = 3
	return nil
}

// appendBlockSegment 为码块追加空白编码段，首段优先使用内联槽位，扩容时修正内联区间引用
// 入参: block 码块
// 返回: error 内存预算错误
func appendBlockSegment(block *packetBlock) error {
	if len(block.segments) == 0 {
		block.inlineSeg[0] = packetSegment{}
		block.segments = block.inlineSeg[:1]
		return nil
	}
	if len(block.segments) < cap(block.segments) {
		block.segments = append(block.segments, packetSegment{})
		return nil
	}
	old := block.segments
	isInline := &old[0] == &block.inlineSeg[0]
	newCap := max(len(old)+1, cap(old)*2)
	if block.budget != nil {
		if err := block.budget.add(uint64(newCap), 48); err != nil {
			newCap = len(old) + 1
			if err := block.budget.add(uint64(newCap), 48); err != nil {
				return err
			}
		}
	}
	next := make([]packetSegment, len(old)+1, newCap)
	copy(next, old)
	for i := range old {
		if len(old[i].parts) == 1 && &old[i].parts[0] == &old[i].inlinePart[0] {
			next[i].parts = next[i].inlinePart[:1]
		}
	}
	if !isInline && block.budget != nil {
		block.budget.used -= uint64(cap(old)) * 48
	}
	block.segments = next
	return nil
}

// appendSegmentPart 向编码段追加码字区间，相邻区间原地合并，首项内联，多段走瓦片Arena
// 入参: segment 编码段, span 码字区间, budget 内存预算, arena 瓦片连续区间分配器
// 返回: error 内存预算错误
func appendSegmentPart(segment *packetSegment, span inputRange, budget *layoutBudget, arena *packetPartArena) error {
	if n := len(segment.parts); n > 0 {
		prev := &segment.parts[n-1]
		if prev.offset+prev.length == span.offset {
			prev.length += span.length
			return nil
		}
	}
	if len(segment.parts) == 0 {
		segment.inlinePart[0] = span
		segment.parts = segment.inlinePart[:1]
		return nil
	}
	if len(segment.parts) < cap(segment.parts) {
		segment.parts = append(segment.parts, span)
		return nil
	}
	old := segment.parts
	isInline := &old[0] == &segment.inlinePart[0]
	if isInline && arena != nil {
		slotCap := max(2, arena.initialCap)
		buf, err := arena.alloc(slotCap, budget)
		if err != nil {
			if slotCap > 2 {
				slotCap = 2
				buf, err = arena.alloc(2, budget)
			}
			if err != nil {
				return err
			}
		}
		buf[0] = segment.inlinePart[0]
		buf[1] = span
		segment.parts = buf[:2:slotCap]
		return nil
	}
	newCap := max(len(old)+1, cap(old)*2)
	if budget != nil {
		if err := budget.add(uint64(newCap), 16); err != nil {
			newCap = len(old) + 1
			if err := budget.add(uint64(newCap), 16); err != nil {
				return err
			}
		}
	}
	next := make([]inputRange, len(old)+1, newCap)
	copy(next, old)
	next[len(old)] = span
	if !isInline && budget != nil && (arena == nil || cap(old) > max(2, arena.initialCap)) {
		budget.used -= uint64(cap(old)) * 16
	}
	segment.parts = next
	return nil
}

// readBlockContribution 读取码块新增的编码遍数及各编码段的数据长度，原地追加到复用贡献切片
// 入参: ctx 上下文, r 位流, block 码块, style 码块方式, dst 复用贡献切片
// 返回: []packetContribution 追加后的贡献切片, error 错误信息
func readBlockContribution(ctx context.Context, r *packetBits, block *packetBlock, style CodeBlockStyle, dst []packetContribution) ([]packetContribution, error) {
	count, err := r.readPassCount()
	if err != nil {
		return dst, err
	}
	total := 3*int(block.bitPlanes) - 2
	if count > total-int(block.passes) {
		return dst, FormatError("packet coding passes exceed bitplanes")
	}
	inc, err := r.readUnaryOnes(ctx, math.MaxInt-8-block.lengthBits)
	if err != nil {
		return dst, err
	}
	block.lengthBits += inc
	for count > 0 {
		first, used := int(block.passes), 0
		if len(block.segments) > 0 {
			used = int(block.segments[len(block.segments)-1].passes)
			first -= used
		}
		capacity := blockSegmentPasses(first, total, style)
		if len(block.segments) == 0 || used == capacity {
			if err := appendBlockSegment(block); err != nil {
				return dst, err
			}
			used = 0
			capacity = blockSegmentPasses(int(block.passes), total, style)
		}
		added := min(count, capacity-used)
		length, err := readCodewordLength(ctx, r, block.lengthBits+bits.Len(uint(added))-1)
		if err != nil {
			return dst, err
		}
		segment := len(block.segments) - 1
		block.segments[segment].passes += int32(added)
		block.passes += int32(added)
		count -= added
		dst, err = appendBudgeted(dst, packetContribution{block: block, segment: segment, passes: added, length: length}, block.budget, 24)
		if err != nil {
			return dst, err
		}
	}
	return dst, nil
}

// readCodewordLength 读取码字长度，允许前导零并检查数值是否超出输入地址范围
// 入参: ctx 上下文, r 位流, width 字段位数
// 返回: uint64 字节数, error 错误信息
func readCodewordLength(ctx context.Context, r *packetBits, width int) (uint64, error) {
	for width > 63 {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		value, err := r.bit()
		if err != nil {
			return 0, err
		}
		if value != 0 {
			return 0, &LimitError{Resource: "codeword length", Limit: math.MaxInt64, Required: math.MaxUint64}
		}
		width--
	}
	return r.bits(width)
}

// locatePacketPrefix 记录码字位置，尾部截断时保留此前的完整编码遍
// 入参: parts 编码段描述, offset 包体起点, end 包体上限, retain 是否保留码字索引, truncated 是否允许最终瓦片分段的尾部截断, arena 瓦片区间分配器
// 返回: int64 包体结束位置, bool 是否存在码字截断, error 错误信息
func locatePacketPrefix(parts []packetContribution, offset, end int64, retain, truncated bool, arena *packetPartArena) (int64, bool, error) {
	if offset < 0 || end < offset {
		return 0, false, FormatError("packet body extent")
	}
	complete := true
	for _, part := range parts {
		if !complete || part.length > uint64(end-offset) {
			if !truncated {
				return 0, false, FormatError("packet codeword exceeds body")
			}
			complete, offset = false, end
			continue
		}
		if retain {
			part.block.retainedPasses += int32(part.passes)
			if !part.block.discard {
				segment := &part.block.segments[part.segment]
				segment.retained = segment.passes
				if part.length > 0 {
					if err := appendSegmentPart(segment, inputRange{offset: offset, length: int64(part.length)}, part.block.budget, arena); err != nil {
						return 0, false, err
					}
				}
			}
		}
		offset += int64(part.length)
	}
	return offset, !complete, nil
}

// loadPacketBlockInto 合并相邻码字读取并复用工作缓冲，底层连续内存单段直接零拷贝引用
// 入参: ctx 上下文, source 输入源, block 码块, limits 资源限制, codewordBuf 复用码字缓冲, segmentsBuf 复用编码段缓冲
// 返回: encodedBlock 已编码的码块, []byte 更新后的码字缓冲, []blockSegment 更新后的编码段缓冲, error 错误信息
func loadPacketBlockInto(ctx context.Context, source *inputSource, block *packetBlock, limits Limits, codewordBuf []byte, segmentsBuf []blockSegment) (encodedBlock, []byte, []blockSegment, error) {
	if err := ctx.Err(); err != nil {
		return encodedBlock{}, codewordBuf, segmentsBuf, err
	}
	limits = limits.normalized()
	count := 0
	for count < len(block.segments) && block.segments[count].retained > 0 {
		count++
	}
	memory, err := checkedProduct("codeword memory", uint64(count), 32, limits.MaxMemoryBytes)
	if err != nil {
		return encodedBlock{}, codewordBuf, segmentsBuf, err
	}
	var length uint64
	for _, segment := range block.segments[:count] {
		for i, part := range segment.parts {
			if i&1023 == 1023 {
				if err := ctx.Err(); err != nil {
					return encodedBlock{}, codewordBuf, segmentsBuf, err
				}
			}
			if part.offset < 0 || part.length < 0 || part.offset > source.size || part.length > source.size-part.offset {
				return encodedBlock{}, codewordBuf, segmentsBuf, FormatError("codeword input extent")
			}
			length, err = checkTotal("codeword memory", length, uint64(part.length), min(limits.MaxMemoryBytes, uint64(^uint(0)>>1)))
			if err != nil {
				return encodedBlock{}, codewordBuf, segmentsBuf, err
			}
			memory, err = checkTotal("codeword memory", memory, uint64(part.length), limits.MaxMemoryBytes)
			if err != nil {
				return encodedBlock{}, codewordBuf, segmentsBuf, err
			}
		}
	}
	var segments []blockSegment
	if cap(segmentsBuf) >= count {
		segments = segmentsBuf[:count]
	} else {
		segments = make([]blockSegment, count)
		segmentsBuf = segments
	}
	var data []byte
	pos := 0
	for i, segment := range block.segments[:count] {
		if len(segment.parts) == 0 {
			segments[i] = blockSegment{passes: int(segment.retained)}
			continue
		}
		span := segment.parts[0]
		part := 1
		for part < len(segment.parts) && segment.parts[part].offset == span.offset+span.length {
			span.length += segment.parts[part].length
			part++
			if part&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return encodedBlock{}, codewordBuf, segmentsBuf, err
				}
			}
		}
		if part == len(segment.parts) {
			if sub, ok := source.slice(span.offset, span.length); ok {
				segments[i] = blockSegment{data: sub, passes: int(segment.retained)}
				continue
			}
		}
		if data == nil {
			if cap(codewordBuf) < int(length) {
				codewordBuf = make([]byte, int(length))
			}
			data = codewordBuf[:int(length)]
		}
		start := pos
		if _, err := source.readAt(ctx, data[pos:pos+int(span.length)], span.offset); err != nil {
			return encodedBlock{}, codewordBuf, segmentsBuf, err
		}
		pos += int(span.length)
		for part < len(segment.parts) {
			if err := ctx.Err(); err != nil {
				return encodedBlock{}, codewordBuf, segmentsBuf, err
			}
			next := segment.parts[part]
			part++
			for part < len(segment.parts) && segment.parts[part].offset == next.offset+next.length {
				next.length += segment.parts[part].length
				part++
				if part&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return encodedBlock{}, codewordBuf, segmentsBuf, err
					}
				}
			}
			if _, err := source.readAt(ctx, data[pos:pos+int(next.length)], next.offset); err != nil {
				return encodedBlock{}, codewordBuf, segmentsBuf, err
			}
			pos += int(next.length)
		}
		segments[i] = blockSegment{data: data[start:pos:pos], passes: int(segment.retained)}
	}
	return encodedBlock{bitPlanes: int(block.bitPlanes), segments: segments}, codewordBuf, segmentsBuf, ctx.Err()
}

// initTagTree 在预分配的连续节点切片上原地构建空标签树，避免逐子带零碎堆分配
// 入参: tree 标签树指针, nodes 预分配节点切片, width 叶层宽度, height 叶层高度
func initTagTree(tree *tagTree, nodes []tagNode, width, height int) {
	tree.nodes = nodes
	tree.leaves = width * height
	for i := range nodes {
		nodes[i].value, nodes[i].parent = math.MaxUint32, -1
	}
	w, h, offset := width, height, 0
	for w != 1 || h != 1 {
		parentOffset, parentWidth := offset+w*h, ceilDiv(w, 2)
		for y := range h {
			for x := range w {
				nodes[offset+y*w+x].parent = parentOffset + (y/2)*parentWidth + x/2
			}
		}
		offset, w, h = parentOffset, parentWidth, ceilDiv(h, 2)
	}
}

// tagTreeNodeCount 按各层实际尺寸计算节点数并检查预算
// 入参: width 叶层宽度, height 叶层高度, limit 节点上限
// 返回: int 节点数, error 错误信息
func tagTreeNodeCount(width, height int, limit uint64) (int, error) {
	if width < 1 || height < 1 {
		return 0, FormatError("tag tree dimensions")
	}
	w, h := width, height
	var total uint64
	for {
		n, err := checkedProduct("tag tree nodes", uint64(w), uint64(h), min(uint64(^uint(0)>>1), limit))
		if err != nil {
			return 0, err
		}
		total, err = checkTotal("tag tree nodes", total, n, min(uint64(^uint(0)>>1), limit))
		if err != nil {
			return 0, err
		}
		if w == 1 && h == 1 {
			return int(total), nil
		}
		w, h = ceilDiv(w, 2), ceilDiv(h, 2)
	}
}

// validatePacketLengthRange 检查长度表中各整数的完整性及取值范围
// 入参: ctx 上下文, source 输入源, span 长度列表区间, buffer 复用缓存
// 返回: error 错误信息
func validatePacketLengthRange(ctx context.Context, source *inputSource, span inputRange, buffer *packetLengthBuffer) error {
	r := packetLengthReader{position: span.offset, end: span.offset + span.length, buffer: buffer}
	for !r.empty() {
		if _, err := r.next(ctx, source); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// mergePacketLengths 合并前后PLT长度表，重叠的数据包长度须一致
// 入参: ctx 上下文, source 输入源, previous 前一长度表的未读部分, current 当前长度表
// 返回: packetLengthReader 合并后的读取器, error 错误信息
func mergePacketLengths(ctx context.Context, source *inputSource, previous, current packetLengthReader) (packetLengthReader, error) {
	a, b := previous, current
	for !a.empty() && !b.empty() {
		x, err := a.next(ctx, source)
		if err != nil {
			return packetLengthReader{}, err
		}
		y, err := b.next(ctx, source)
		if err != nil {
			return packetLengthReader{}, err
		}
		if x != y {
			return packetLengthReader{}, FormatError("overlapping PLT lengths disagree")
		}
	}
	if a.empty() {
		return current, ctx.Err()
	}
	return previous, ctx.Err()
}

// checkPacketLengths 核对数据包长度，尾包截断时允许长度表保留原始长度
// 入参: ctx 上下文, source 输入源, main PLM读取器, tile PLT读取器, required 是否必须有PLM条目, actual 实际包长, declared 根据包头计算的包长，负值表示包头被截断, optionalSOP 是否允许长度表计入已截去的SOP
// 返回: error 错误信息
func checkPacketLengths(ctx context.Context, source *inputSource, main, tile *packetLengthReader, required bool, actual, declared int64, optionalSOP bool) error {
	for i, r := range []*packetLengthReader{main, tile} {
		if r.empty() && !(i == 0 && required) {
			continue
		}
		length, err := r.next(ctx, source)
		if err == io.EOF {
			return FormatError("missing PLM packet length")
		}
		if err != nil {
			return err
		}
		if length != actual && !(declared >= actual && length == declared) && !(declared < 0 && length >= actual) && !(optionalSOP && declared <= math.MaxInt64-6 && length == declared+6) {
			return FormatError("packet length disagrees with packet header")
		}
	}
	return ctx.Err()
}

// zeroPacketPrefix 解析连续的零包体数据包，不保留对包头状态和内存预算的修改
// 入参: ctx 上下文, headers 当前集中包头, future 后续分段, layouts 分量分区, params 瓦片参数, limits 资源限制, budget 内存预算, limit 最多预读的数据包数
// 返回: int64 零包体数据包数, error 读取或解析错误
func zeroPacketPrefix(ctx context.Context, headers packedHeaders, future []*tilePart, layouts []componentLayout, params tileParameters, limits Limits, budget *layoutBudget, limit int64) (int64, error) {
	used := budget.used
	var states map[*precinctLayout]packetProbeState
	defer func() {
		for area, state := range states {
			area.bands, area.nextLayer = state.bands, state.layer
		}
		budget.used = used
	}()
	if err := budget.add(uint64(len(headers.ranges)), 16); err != nil {
		return 0, err
	}
	headers.ranges = slices.Clone(headers.ranges)
	for _, part := range future {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		ranges, err := orderedPacked(part.packed, budget)
		if err != nil {
			return 0, err
		}
		err = headers.append(ranges, budget)
		budget.used -= uint64(len(ranges)) * 16
		if err != nil {
			return 0, err
		}
	}
	count := int64(0)
	var parts []packetContribution
	for _, volume := range params.volumes {
		volume.layerEnd = min(volume.layerEnd, params.defaults.layers)
		err := walkPacketVolumeBudget(ctx, layouts, volume, limits, budget, func(address packetAddress) error {
			if count == limit || headers.remaining == 0 {
				return errTilePartEnd
			}
			if _, exists := states[address.area]; !exists {
				if err := budget.add(1, 256); err != nil {
					return err
				}
				bands, err := clonePacketProbeBands(ctx, address.area.bands, budget)
				if err != nil {
					return err
				}
				if states == nil {
					states = make(map[*precinctLayout]packetProbeState)
				}
				states[address.area] = packetProbeState{bands: address.area.bands, layer: address.area.nextLayer}
				address.area.bands = bands
			}
			if err := headers.beginPacket(); err != nil {
				return err
			}
			reader := packetBits{packed: &headers}
			var err error
			parts, err = readPacketHeader(ctx, &reader, address.area.bands, address.layer, params.styles[address.component].style, parts)
			if err != nil {
				return err
			}
			if params.defaults.eph {
				for _, expected := range []byte{255, 0x92} {
					value, err := headers.ReadByte()
					if err != nil {
						return err
					}
					if value != expected {
						return FormatError("missing EPH")
					}
				}
			}
			for _, part := range parts {
				if part.length != 0 {
					return errTilePartEnd
				}
			}
			count++
			return nil
		})
		if errors.Is(err, errTilePartEnd) {
			return count, nil
		}
		if err != nil {
			return 0, err
		}
	}
	return count, ctx.Err()
}

// clonePacketProbeBands 复制包头解析会修改的码块和标签树状态，码字位置仍引用原数据
// 入参: ctx 上下文, bands 子带状态, budget 内存预算
// 返回: []packetBand 独立包头状态, error 资源或取消错误
func clonePacketProbeBands(ctx context.Context, bands []packetBand, budget *layoutBudget) ([]packetBand, error) {
	if err := budget.add(uint64(len(bands)), 128); err != nil {
		return nil, err
	}
	result := slices.Clone(bands)
	for i := range result {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		band := &result[i]
		if err := budget.add(uint64(len(band.blocks)), 128); err != nil {
			return nil, err
		}
		origBlocks := band.blocks
		band.blocks = slices.Clone(origBlocks)
		for b := range band.blocks {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			orig := &origBlocks[b]
			block := &band.blocks[b]
			if len(orig.segments) == 1 && &orig.segments[0] == &orig.inlineSeg[0] {
				if len(orig.inlineSeg[0].parts) == 1 && &orig.inlineSeg[0].parts[0] == &orig.inlineSeg[0].inlinePart[0] {
					block.inlineSeg[0].parts = block.inlineSeg[0].inlinePart[:1]
				}
				block.segments = block.inlineSeg[:1]
			} else if len(orig.segments) > 0 {
				if err := budget.add(uint64(len(orig.segments)), 48); err != nil {
					return nil, err
				}
				segs := slices.Clone(orig.segments)
				for k := range segs {
					if len(orig.segments[k].parts) == 1 && &orig.segments[k].parts[0] == &orig.segments[k].inlinePart[0] {
						segs[k].parts = segs[k].inlinePart[:1]
					}
				}
				block.segments = segs
			}
			block.budget = budget
		}
		for _, target := range []**tagTree{&band.inclusion, &band.zeroPlanes} {
			if *target == nil {
				continue
			}
			if err := budget.add(uint64(len((*target).nodes))+1, 32); err != nil {
				return nil, err
			}
			*target = &tagTree{nodes: slices.Clone((*target).nodes), leaves: (*target).leaves}
		}
	}
	return result, nil
}

// orderedPacked 检查并按序排列集中包头标记
// 入参: packed 标记索引与区间, budget 元数据预算
// 返回: []inputRange 有序区间, error 错误信息
func orderedPacked(packed map[byte]inputRange, budget *layoutBudget) ([]inputRange, error) {
	for i := range len(packed) {
		if _, ok := packed[byte(i)]; !ok {
			return nil, FormatError("packed header marker sequence")
		}
	}
	if err := budget.add(uint64(len(packed)), 16); err != nil {
		return nil, err
	}
	result := make([]inputRange, len(packed))
	for i := range result {
		result[i] = packed[byte(i)]
	}
	return result, nil
}

// walkPacketVolumeBudget 按渐进顺序访问数据包，标准五种渐进顺序优先走零排序直出迭代器
// 入参: ctx 上下文, components 分量分区, volume 渐进范围, limits 资源限制, budget 累计预算, visit 数据包回调
// 返回: error 错误信息
func walkPacketVolumeBudget(ctx context.Context, components []componentLayout, volume progressionVolume, limits Limits, budget *layoutBudget, visit func(packetAddress) error) error {
	if volume.order > CPRL || volume.componentStart < 0 || volume.componentEnd > 16384 || volume.componentStart >= volume.componentEnd || volume.resolutionStart < 0 || volume.resolutionEnd > 33 || volume.resolutionStart >= volume.resolutionEnd || volume.layerEnd < 1 || volume.layerEnd > 65535 || visit == nil {
		return FormatError("progression volume")
	}
	volume.componentEnd = min(volume.componentEnd, len(components))
	if volume.componentStart >= volume.componentEnd {
		return ctx.Err()
	}
	maxRes := 0
	for c := volume.componentStart; c < volume.componentEnd; c++ {
		maxRes = max(maxRes, min(volume.resolutionEnd, len(components[c].resolutions)))
	}
	if volume.resolutionStart >= maxRes {
		return ctx.Err()
	}
	checked := 0
	switch volume.order {
	case LRCP:
		for layer := 0; layer < volume.layerEnd; layer++ {
			for r := volume.resolutionStart; r < maxRes; r++ {
				for c := volume.componentStart; c < volume.componentEnd; c++ {
					if r >= len(components[c].resolutions) {
						continue
					}
					precincts := components[c].resolutions[r].precincts
					for p := range precincts {
						if checked&63 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						checked++
						if err := visitPacketLayer(packetAddress{component: c, resolution: r, precinct: p, area: &precincts[p]}, layer, visit); err != nil {
							return err
						}
					}
				}
			}
		}
		return ctx.Err()
	case RLCP:
		for r := volume.resolutionStart; r < maxRes; r++ {
			for layer := 0; layer < volume.layerEnd; layer++ {
				for c := volume.componentStart; c < volume.componentEnd; c++ {
					if r >= len(components[c].resolutions) {
						continue
					}
					precincts := components[c].resolutions[r].precincts
					for p := range precincts {
						if checked&63 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						checked++
						if err := visitPacketLayer(packetAddress{component: c, resolution: r, precinct: p, area: &precincts[p]}, layer, visit); err != nil {
							return err
						}
					}
				}
			}
		}
		return ctx.Err()
	case RPCL:
		if volume.componentEnd-volume.componentStart <= 64 {
			var cursorsBuf [64]packetStreamCursor
			for r := volume.resolutionStart; r < maxRes; r++ {
				cursors := cursorsBuf[:0]
				for c := volume.componentStart; c < volume.componentEnd; c++ {
					if r < len(components[c].resolutions) && len(components[c].resolutions[r].precincts) > 0 {
						cursors = append(cursors, packetStreamCursor{component: c, resolution: r, precincts: components[c].resolutions[r].precincts})
					}
				}
				if err := walkMergedPacketCursors(ctx, cursors, volume.layerEnd, &checked, visit); err != nil {
					return err
				}
			}
			return ctx.Err()
		}
	case CPRL:
		var cursorsBuf [33]packetStreamCursor
		for c := volume.componentStart; c < volume.componentEnd; c++ {
			cursors := cursorsBuf[:0]
			rEnd := min(volume.resolutionEnd, len(components[c].resolutions))
			for r := volume.resolutionStart; r < rEnd; r++ {
				if len(components[c].resolutions[r].precincts) > 0 {
					cursors = append(cursors, packetStreamCursor{component: c, resolution: r, precincts: components[c].resolutions[r].precincts})
				}
			}
			if err := walkMergedPacketCursors(ctx, cursors, volume.layerEnd, &checked, visit); err != nil {
				return err
			}
		}
		return ctx.Err()
	case PCRL:
		streams := 0
		for c := volume.componentStart; c < volume.componentEnd; c++ {
			rEnd := min(volume.resolutionEnd, len(components[c].resolutions))
			for r := volume.resolutionStart; r < rEnd; r++ {
				if len(components[c].resolutions[r].precincts) > 0 {
					streams++
				}
			}
		}
		if streams <= 64 {
			var cursorsBuf [64]packetStreamCursor
			cursors := cursorsBuf[:0]
			for c := volume.componentStart; c < volume.componentEnd; c++ {
				rEnd := min(volume.resolutionEnd, len(components[c].resolutions))
				for r := volume.resolutionStart; r < rEnd; r++ {
					if len(components[c].resolutions[r].precincts) > 0 {
						cursors = append(cursors, packetStreamCursor{component: c, resolution: r, precincts: components[c].resolutions[r].precincts})
					}
				}
			}
			return walkMergedPacketCursors(ctx, cursors, volume.layerEnd, &checked, visit)
		}
	}
	limits = limits.normalized()
	var count uint64
	for c := volume.componentStart; c < volume.componentEnd; c++ {
		for r := volume.resolutionStart; r < min(volume.resolutionEnd, len(components[c].resolutions)); r++ {
			var err error
			count, err = checkTotal("packet index", count, uint64(len(components[c].resolutions[r].precincts)), min(limits.MaxMemoryBytes/40, uint64(^uint(0)>>1)))
			if err != nil {
				return err
			}
		}
	}
	if budget != nil {
		if err := budget.add(count, 40); err != nil {
			return err
		}
		defer func() { budget.used -= count * 40 }()
	}
	entries := make([]packetAddress, 0, int(count))
	for c := volume.componentStart; c < volume.componentEnd; c++ {
		for r := volume.resolutionStart; r < min(volume.resolutionEnd, len(components[c].resolutions)); r++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for p := range components[c].resolutions[r].precincts {
				area := &components[c].resolutions[r].precincts[p]
				entries = append(entries, packetAddress{component: c, resolution: r, precinct: p, area: area})
			}
		}
	}
	slices.SortFunc(entries, func(a, b packetAddress) int {
		return comparePacketAddress(a, b, volume.order)
	})
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, entry := range entries {
		for layer := entry.area.nextLayer; layer < volume.layerEnd; layer++ {
			if checked&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			checked++
			if err := visitPacketLayer(entry, layer, visit); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// packetCursorLess 按位置(Y,X)、分量、分辨率、区域序号比较两个多路归并游标
// 入参: a 第一游标, b 第二游标
// 返回: bool a是否应排在b之前
func packetCursorLess(a, b packetStreamCursor) bool {
	pa, pb := a.precincts[a.precinct].position, b.precincts[b.precinct].position
	if pa.Y != pb.Y {
		return pa.Y < pb.Y
	}
	if pa.X != pb.X {
		return pa.X < pb.X
	}
	if a.component != b.component {
		return a.component < b.component
	}
	if a.resolution != b.resolution {
		return a.resolution < b.resolution
	}
	return a.precinct < b.precinct
}

// walkMergedPacketCursors 使用栈上零分配最小堆对有序区域流执行K路归并直出迭代
// 入参: ctx 上下文, cursors 非空区域游标切片, layerEnd 质量层终点, checked 上下文检查计数指针, visit 回调
// 返回: error 错误信息
func walkMergedPacketCursors(ctx context.Context, cursors []packetStreamCursor, layerEnd int, checked *int, visit func(packetAddress) error) error {
	n := len(cursors)
	if n == 0 {
		return ctx.Err()
	}
	if n == 1 {
		cur := cursors[0]
		for p := range cur.precincts {
			area := &cur.precincts[p]
			entry := packetAddress{component: cur.component, resolution: cur.resolution, precinct: p, area: area}
			for layer := area.nextLayer; layer < layerEnd; layer++ {
				if *checked&63 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				*checked++
				if err := visitPacketLayer(entry, layer, visit); err != nil {
					return err
				}
			}
		}
		return ctx.Err()
	}
	for i := n/2 - 1; i >= 0; i-- {
		siftDownPacketCursors(cursors, i, n)
	}
	for n > 0 {
		top := &cursors[0]
		p := top.precinct
		area := &top.precincts[p]
		entry := packetAddress{component: top.component, resolution: top.resolution, precinct: p, area: area}
		for layer := area.nextLayer; layer < layerEnd; layer++ {
			if *checked&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			*checked++
			if err := visitPacketLayer(entry, layer, visit); err != nil {
				return err
			}
		}
		top.precinct++
		if top.precinct == len(top.precincts) {
			n--
			cursors[0] = cursors[n]
		}
		if n > 1 {
			siftDownPacketCursors(cursors, 0, n)
		}
	}
	return ctx.Err()
}

// siftDownPacketCursors 维护最小堆堆序性质
// 入参: heap 游标堆切片, i 下沉起点, n 有效堆大小
func siftDownPacketCursors(heap []packetStreamCursor, i, n int) {
	for {
		left := i*2 + 1
		if left >= n {
			return
		}
		smallest := left
		if right := left + 1; right < n && packetCursorLess(heap[right], heap[left]) {
			smallest = right
		}
		if !packetCursorLess(heap[smallest], heap[i]) {
			return
		}
		heap[i], heap[smallest] = heap[smallest], heap[i]
		i = smallest
	}
}

// visitPacketLayer 访问指定质量层的数据包，跳过已访问的层
// 入参: entry 数据包区域, layer 质量层, visit 回调
// 返回: error 错误信息
func visitPacketLayer(entry packetAddress, layer int, visit func(packetAddress) error) error {
	if entry.area.nextLayer > layer {
		return nil
	}
	if entry.area.nextLayer != layer {
		return FormatError("packet layer gap")
	}
	entry.layer = layer
	if err := visit(entry); err != nil {
		return err
	}
	entry.area.nextLayer++
	return nil
}

// comparePacketAddress 比较同一渐进顺序内的区域次序
// 入参: a 第一区域, b 第二区域, order 渐进顺序
// 返回: int 排序结果
func comparePacketAddress(a, b packetAddress, order Progression) int {
	position := func() int {
		return cmp.Or(cmp.Compare(a.area.position.Y, b.area.position.Y), cmp.Compare(a.area.position.X, b.area.position.X))
	}
	switch order {
	case LRCP, RLCP:
		return cmp.Or(cmp.Compare(a.resolution, b.resolution), cmp.Compare(a.component, b.component), cmp.Compare(a.precinct, b.precinct))
	case RPCL:
		return cmp.Or(cmp.Compare(a.resolution, b.resolution), position(), cmp.Compare(a.component, b.component), cmp.Compare(a.precinct, b.precinct))
	case PCRL:
		return cmp.Or(position(), cmp.Compare(a.component, b.component), cmp.Compare(a.resolution, b.resolution), cmp.Compare(a.precinct, b.precinct))
	default:
		return cmp.Or(cmp.Compare(a.component, b.component), position(), cmp.Compare(a.resolution, b.resolution), cmp.Compare(a.precinct, b.precinct))
	}
}

// newRegionBlockCache 创建指定字节上限的码块解码缓存，上限不足时返回nil
// 入参: limit 内存预算上限
// 返回: *regionBlockCache 码块缓存
func newRegionBlockCache(limit uint64) *regionBlockCache {
	if limit < 4096 {
		return nil
	}
	return &regionBlockCache{entries: make(map[*packetBlock]*cachedBlock), limit: limit}
}

// unref 递减缓存码块快照的并发引用计数，归零时将底层池化切片归还分桶池
func (b *cachedBlock) unref() {
	if b.refs.Add(-1) == 0 {
		b.release()
	}
}

// add 检查标记编号并保存不含编号的参数区间
// 入参: segment 标记段, budget 索引预算
// 返回: error 错误信息
func (t *packetLengthTable) add(segment markerSegment, budget *layoutBudget) error {
	if len(segment.data) < 2 {
		return FormatError("packet length marker size")
	}
	index := segment.data[0]
	if _, exists := (*t)[index]; exists {
		return FormatError("duplicate packet length marker index")
	}
	if err := budget.add(1, 128); err != nil {
		return err
	}
	if *t == nil {
		*t = make(packetLengthTable)
	}
	(*t)[index] = inputRange{offset: segment.offset + 5, length: int64(len(segment.data) - 1)}
	return nil
}

// ordered 按标记编号排列数据区间，分配前检查峰值内存
// 入参: budget 索引预算
// 返回: []inputRange 有序区间, error 错误信息
func (t packetLengthTable) ordered(budget *layoutBudget) ([]inputRange, error) {
	if err := budget.add(uint64(len(t)), 16); err != nil {
		return nil, err
	}
	ranges := make([]inputRange, 0, len(t))
	for index := range 256 {
		if span, ok := t[byte(index)]; ok {
			ranges = append(ranges, span)
		}
	}
	return ranges, nil
}

// advance 跳过已读完的区间，保留当前标记内的读取边界
// 返回: bool 是否仍有数据
func (r *packetLengthReader) advance() bool {
	for r.position == r.end {
		if r.index == len(r.ranges) {
			return false
		}
		span := r.ranges[r.index]
		r.index++
		r.position, r.end = span.offset, span.offset+span.length
	}
	return true
}

// empty 判断所有区间是否均已读完
// 返回: bool 是否读完
func (r *packetLengthReader) empty() bool {
	return r.index == len(r.ranges) && r.position == r.end
}

// leadingZeros 统计当前位置起连续的零长度数据包，不改变读取位置
// 入参: ctx 上下文, source 输入源
// 返回: int64 零长度数据包数量, error 错误信息
func (r packetLengthReader) leadingZeros(ctx context.Context, source *inputSource) (int64, error) {
	count := int64(0)
	for !r.empty() {
		length, err := r.next(ctx, source)
		if err != nil {
			return 0, err
		}
		if length != 0 {
			break
		}
		count++
	}
	return count, ctx.Err()
}

// readByte 从当前区间读取字节，缓存中没有所需数据时才访问输入源
// 入参: ctx 上下文, source 输入源
// 返回: byte 字节, error 错误信息
func (r *packetLengthReader) readByte(ctx context.Context, source *inputSource) (byte, error) {
	if r.position == r.end {
		return 0, io.EOF
	}
	if r.buffer == nil {
		r.buffer = &packetLengthBuffer{}
	}
	b := r.buffer
	if r.position < b.offset || r.position-b.offset >= int64(b.count) {
		length := int(min(int64(len(b.data)), r.end-r.position))
		count, err := source.readAt(ctx, b.data[:length], r.position)
		if err != nil {
			return 0, err
		}
		b.offset, b.count = r.position, count
	}
	value := b.data[r.position-b.offset]
	r.position++
	return value, nil
}

// next 读取按七位分组编码的数据包长度，不允许跨越标记边界
// 入参: ctx 上下文, source 输入源
// 返回: int64 数据包字节数, error 错误信息
func (r *packetLengthReader) next(ctx context.Context, source *inputSource) (int64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if !r.advance() {
		return 0, io.EOF
	}
	var length int64
	for {
		value, err := r.readByte(ctx, source)
		if err == io.EOF {
			return 0, FormatError("unterminated packet length")
		}
		if err != nil {
			return 0, err
		}
		if length > (math.MaxInt64-int64(value&127))/128 {
			return 0, FormatError("packet length overflow")
		}
		length = length*128 + int64(value&127)
		if value&128 == 0 {
			return length, nil
		}
	}
}

// indexPacketLengths 校验PLM和PLT长度表，并建立可重复读取的区间索引
// 入参: ctx 上下文, source 输入源, budget 索引预算
// 返回: error 错误信息
func (s *streamIndex) indexPacketLengths(ctx context.Context, source *inputSource, budget *layoutBudget) error {
	present := len(s.packetLengths) != 0
	for _, part := range s.parts {
		present = present || len(part.lengths) != 0
	}
	if !present {
		return ctx.Err()
	}
	if err := budget.add(1, 512); err != nil {
		return err
	}
	defer func() { budget.used -= 512 }()
	buffer := &packetLengthBuffer{}
	if len(s.packetLengths) != 0 {
		if err := s.indexMainPacketLengths(ctx, source, budget, buffer); err != nil {
			return err
		}
	}
	for _, part := range s.parts {
		if len(part.lengths) == 0 {
			continue
		}
		ranges, err := part.lengths.ordered(budget)
		if err != nil {
			return err
		}
		for _, span := range ranges {
			if err := validatePacketLengthRange(ctx, source, span, buffer); err != nil {
				return err
			}
		}
		part.plt = ranges
		budget.used -= uint64(len(part.lengths)) * 128
		part.lengths = nil
	}
	return ctx.Err()
}

// indexMainPacketLengths 按瓦片分段顺序拆分PLM，每组包长编码最多255字节
// 入参: ctx 上下文, source 输入源, budget 索引预算, buffer 复用缓存
// 返回: error 错误信息
func (s *streamIndex) indexMainPacketLengths(ctx context.Context, source *inputSource, budget *layoutBudget, buffer *packetLengthBuffer) error {
	ranges, err := s.packetLengths.ordered(budget)
	if err != nil {
		return err
	}
	defer func() { budget.used -= uint64(len(ranges)) * 16 }()
	r := packetLengthReader{ranges: ranges, buffer: buffer}
	for _, part := range s.parts {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !r.advance() {
			return FormatError("missing PLM tile-part")
		}
		count, err := r.readByte(ctx, source)
		if err != nil {
			return err
		}
		remaining := int64(count)
		if remaining > 0 && r.position == r.end {
			return FormatError("PLM marker ends before first packet length")
		}
		part.plm = []inputRange{}
		for remaining > 0 {
			if !r.advance() {
				return FormatError("truncated PLM tile-part")
			}
			length := min(remaining, r.end-r.position)
			span := inputRange{offset: r.position, length: length}
			if err := validatePacketLengthRange(ctx, source, span, buffer); err != nil {
				return err
			}
			part.plm, err = appendBudgeted(part.plm, span, budget, 16)
			if err != nil {
				return err
			}
			remaining -= length
			r.position += length
		}
	}
	if r.advance() {
		return FormatError("extra PLM tile-part")
	}
	budget.used -= uint64(len(s.packetLengths)) * 128
	s.packetLengths = nil
	return ctx.Err()
}

// ReadByte 顺序读取当前标记内的包头字节
// 返回: byte 字节, error 错误信息
func (r *packedHeaders) ReadByte() (byte, error) {
	if r.current.position == r.current.end {
		return 0, io.ErrUnexpectedEOF
	}
	value, err := r.current.ReadByte()
	if err == nil {
		r.remaining--
	}
	return value, err
}

// append 追加包头区间并预留索引内存
// 入参: ranges 包头区间, budget 元数据预算
// 返回: error 错误信息
func (r *packedHeaders) append(ranges []inputRange, budget *layoutBudget) error {
	var err error
	r.ranges, err = appendBudgetedSlice(r.ranges, ranges, budget, 16)
	if err != nil {
		return err
	}
	for _, part := range ranges {
		r.remaining += part.length
	}
	return nil
}

// beginPacket 定位下一个集中存储的包头，单个包头不得跨越标记边界
// 返回: error 错误信息
func (r *packedHeaders) beginPacket() error {
	for r.current.position == r.current.end {
		if r.index == len(r.ranges) {
			return io.EOF
		}
		part := r.ranges[r.index]
		r.index++
		r.current.reset(r.ctx, r.source, part.offset, part.offset+part.length, nil)
	}
	return nil
}

// emptyPrefix 在指定数量内统计连续空包，不改变读取位置
// 入参: eph 是否包含EPH, limit 最多统计的空包数量
// 返回: int64 空包数量, error 错误信息
func (r packedHeaders) emptyPrefix(eph bool, limit int64) (int64, error) {
	if r.current.buf != nil {
		r.current.buf = nil
		r.current.data = nil
		r.current.start = 0
		r.current.count = 0
	}
	count := int64(0)
	size := int64(1)
	if eph {
		size += 2
	}
	for count < limit && r.remaining >= size {
		if err := r.beginPacket(); err != nil {
			return 0, err
		}
		if r.current.end-r.current.position < size {
			break
		}
		value, err := r.ReadByte()
		if err != nil {
			return 0, err
		}
		if value&128 != 0 {
			break
		}
		if eph {
			first, err := r.ReadByte()
			if err != nil {
				return 0, err
			}
			second, err := r.ReadByte()
			if err != nil {
				return 0, err
			}
			if first != 255 || second != 0x92 {
				break
			}
		}
		count++
	}
	return count, r.ctx.Err()
}

// trailingEmptyPackets 根据集中包头和后续长度表确定分段末尾的零包体数据包数量
// 入参: lengths 未读长度表, future 后续瓦片分段, eph 是否包含EPH, budget 索引内存预算, probe 非空包头的预读回调，可为nil
// 返回: int64 零包体数据包数量, error 错误信息
func (r packedHeaders) trailingEmptyPackets(lengths packetLengthReader, future []*tilePart, eph bool, budget *layoutBudget, probe func(packedHeaders, []*tilePart, int64) (int64, error)) (int64, error) {
	count, err := lengths.leadingZeros(r.ctx, r.source)
	if err != nil || count == 0 {
		return count, err
	}
	boundary, shared := -1, int64(0)
	for i, part := range future {
		if err := r.ctx.Err(); err != nil {
			return 0, err
		}
		if len(part.plt) > 0 {
			next := packetLengthReader{ranges: part.plt, buffer: lengths.buffer}
			shared, err = next.leadingZeros(r.ctx, r.source)
			if err != nil {
				return 0, err
			}
			boundary = i
			break
		}
	}
	if boundary < 0 || shared == 0 {
		return count, r.ctx.Err()
	}
	target := count + min(shared, math.MaxInt64-count)
	empty, err := r.emptyPrefix(eph, target)
	if err != nil {
		return 0, err
	}
	size := int64(1)
	if eph {
		size += 2
	}
	complete := empty*size == r.remaining
	for _, part := range future[:boundary+1] {
		if empty == target || !complete {
			break
		}
		if len(part.packed) > 0 {
			ranges, err := orderedPacked(part.packed, budget)
			if err != nil {
				return 0, err
			}
			next := packedHeaders{ctx: r.ctx, source: r.source, ranges: ranges}
			for _, span := range ranges {
				next.remaining += span.length
			}
			additional, err := next.emptyPrefix(eph, target-empty)
			budget.used -= uint64(len(ranges)) * 16
			if err != nil {
				return 0, err
			}
			empty += additional
			complete = additional*size == next.remaining
		}
	}
	if empty < target && !complete && probe != nil {
		empty, err = probe(r, future[:boundary+1], target)
		if err != nil {
			return 0, err
		}
	}
	return min(count, max(0, empty-shared)), r.ctx.Err()
}

// indexPackedHeaders 按码流中的瓦片分段顺序拆分PPM包头
// 入参: ctx 上下文, source 输入源, budget 元数据预算
// 返回: error 错误信息
func (s *streamIndex) indexPackedHeaders(ctx context.Context, source *inputSource, budget *layoutBudget) error {
	if len(s.main.packed) == 0 {
		return nil
	}
	ranges, err := orderedPacked(s.main.packed, budget)
	if err != nil {
		return err
	}
	defer func() { budget.used -= uint64(len(ranges)) * 16 }()
	index, offset := 0, int64(0)
	for _, part := range s.parts {
		for index < len(ranges) && offset == ranges[index].length {
			index++
			offset = 0
		}
		if index == len(ranges) || ranges[index].length-offset < 4 {
			return FormatError("PPM tile-part length")
		}
		var data [4]byte
		if _, err := source.readAt(ctx, data[:], ranges[index].offset+offset); err != nil {
			return err
		}
		offset += 4
		remaining := int64(binary.BigEndian.Uint32(data[:]))
		for remaining > 0 {
			if index == len(ranges) {
				return FormatError("truncated PPM packet headers")
			}
			length := min(remaining, ranges[index].length-offset)
			if length > 0 {
				part.headers, err = appendBudgeted(part.headers, inputRange{offset: ranges[index].offset + offset, length: length}, budget, 16)
				if err != nil {
					return err
				}
				offset += length
				remaining -= length
			}
			if offset == ranges[index].length {
				index++
				offset = 0
			}
		}
	}
	if index < len(ranges) && !(index == len(ranges)-1 && offset == ranges[index].length) {
		return FormatError("unconsumed PPM packet headers")
	}
	return nil
}

// path 生成叶节点到根节点的访问路径
// 入参: leaf 叶节点索引, result 路径缓冲
// 返回: int 路径长度, error 错误信息
func (t *tagTree) path(leaf int, result *[65]int) (int, error) {
	if leaf < 0 || leaf >= t.leaves {
		return 0, FormatError("tag tree leaf index")
	}
	length := 0
	for node := leaf; node >= 0; node = t.nodes[node].parent {
		result[length] = node
		length++
	}
	return length, nil
}

// decode 查询标签值是否小于阈值，使用64位寄存器批量跳过连续零位并保留跨质量层状态
// 入参: r 数据包位流, leaf 叶节点索引, threshold 查询阈值
// 返回: bool 是否小于阈值, error 错误信息
func (t *tagTree) decode(r *packetBits, leaf int, threshold uint32) (bool, error) {
	_, ok, err := t.decodeValue(r, leaf, threshold)
	return ok, err
}

// decodeValue 单趟从根到叶解析标签树节点精确值，消除重复路径遍历并通过前导零计数批量消费连续零位
// 入参: r 数据包位流, leaf 叶节点索引, limit 查询上限阈值
// 返回: uint32 解析出的叶节点值, bool 叶节点值是否小于上限, error 错误信息
func (t *tagTree) decodeValue(r *packetBits, leaf int, limit uint32) (uint32, bool, error) {
	var path [65]int
	length, err := t.path(leaf, &path)
	if err != nil {
		return 0, false, err
	}
	nodes := t.nodes
	low := uint32(0)
	for i := length - 1; i >= 0; i-- {
		node := &nodes[path[i]]
		if node.low < low {
			node.low = low
		}
		for node.low < limit && node.low < node.value {
			if r.nbits == 0 {
				if err := r.refill(); err != nil {
					return 0, false, err
				}
			}
			if int64(r.buf) < 0 {
				r.buf <<= 1
				r.nbits--
				node.value = node.low
				break
			}
			need := limit - node.low
			lz := uint32(bits.LeadingZeros64(r.buf))
			avail := uint32(r.nbits)
			if lz < avail && lz < need {
				shift := lz + 1
				r.buf <<= shift
				r.nbits -= uint8(shift)
				node.low += lz
				node.value = node.low
				break
			}
			take := min(avail, need)
			r.buf <<= take
			r.nbits -= uint8(take)
			node.low += take
		}
		low = node.low
	}
	val := nodes[leaf].value
	return val, val < limit, nil
}

// encode 编码标签值与阈值的比较结果，保留跨质量层状态
// 入参: w 数据包位流, leaf 叶节点索引, threshold 查询阈值
// 返回: error 错误信息
func (t *tagTree) encode(w *packetWriter, leaf int, threshold uint32) error {
	var path [65]int
	length, err := t.path(leaf, &path)
	if err != nil {
		return err
	}
	low := uint32(0)
	for i := length - 1; i >= 0; i-- {
		node := &t.nodes[path[i]]
		node.low = max(node.low, low)
		for node.low < threshold {
			if node.low >= node.value {
				if !node.known {
					w.bit(1)
					node.known = true
				}
				break
			}
			w.bit(0)
			node.low++
		}
		low = node.low
	}
	return nil
}

// release 将缓存码块持有的池化系数切片归还分桶池
func (b *cachedBlock) release() {
	if b == nil {
		return
	}
	if b.int32s != nil {
		releaseInt32Slice(b.int32s)
		b.int32s = nil
	}
	if b.float32s != nil {
		releaseFloat32Slice(b.float32s)
		b.float32s = nil
	}
	if b.int64s != nil {
		releaseInt64Slice(b.int64s)
		b.int64s = nil
	}
	if b.floats != nil {
		releaseFloat64Slice(b.floats)
		b.floats = nil
	}
}

// memory 返回当前码块缓存占用的内存字节数
// 返回: uint64 缓存字节数
func (c *regionBlockCache) memory() uint64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	used := c.used
	c.mu.Unlock()
	return used
}

// pushFront 将缓存条目插入双向链表头部作为最近访问项
// 入参: entry 缓存条目, cost 条目占用字节数
func (l *lruList) pushFront(entry *cachedBlock, cost uint64) {
	entry.prev = nil
	entry.next = l.head
	if l.head != nil {
		l.head.prev = entry
	} else {
		l.tail = entry
	}
	l.head = entry
	l.bytes += cost
}

// remove 将缓存条目从双向链表中O(1)摘除
// 入参: entry 缓存条目, cost 条目占用字节数
func (l *lruList) remove(entry *cachedBlock, cost uint64) {
	if entry.prev != nil {
		entry.prev.next = entry.next
	} else {
		l.head = entry.next
	}
	if entry.next != nil {
		entry.next.prev = entry.prev
	} else {
		l.tail = entry.prev
	}
	entry.prev = nil
	entry.next = nil
	l.bytes -= cost
}

// moveToFront 将已存在条目O(1)移至链表头部刷新访问序
// 入参: entry 缓存条目
func (l *lruList) moveToFront(entry *cachedBlock) {
	if l.head == entry {
		return
	}
	if entry.prev != nil {
		entry.prev.next = entry.next
	}
	if entry.next != nil {
		entry.next.prev = entry.prev
	} else {
		l.tail = entry.prev
	}
	entry.prev = nil
	entry.next = l.head
	if l.head != nil {
		l.head.prev = entry
	} else {
		l.tail = entry
	}
	l.head = entry
}

// popTail 弹出当前分桶最久未访问的尾部条目
// 返回: *cachedBlock 尾部条目
func (l *lruList) popTail() *cachedBlock {
	entry := l.tail
	if entry == nil {
		return nil
	}
	cost := entry.bytes + cachedBlockEntryOverhead
	l.remove(entry, cost)
	return entry
}

// evictHighestLocked 在持有锁状态下O(1)淘汰指定最小级别及以上的最高频最久未访问条目
// 入参: minLevel 允许淘汰的最低分辨率级
// 返回: bool 是否成功淘汰一条目
func (c *regionBlockCache) evictHighestLocked(minLevel int) bool {
	mask := c.nonEmptyMask & (^uint64(0) << uint(minLevel))
	if mask == 0 {
		return false
	}
	lvl := 63 - bits.LeadingZeros64(mask)
	list := &c.levels[lvl]
	victim := list.popTail()
	if victim == nil {
		return false
	}
	if list.head == nil {
		c.nonEmptyMask &^= uint64(1) << uint(lvl)
	}
	delete(c.entries, victim.key)
	c.used -= victim.bytes + cachedBlockEntryOverhead
	victim.key = nil
	victim.unref()
	return true
}

// clear 释放全部缓存条目的池化缓冲并清空分桶链表
func (c *regionBlockCache) clear() {
	if c == nil {
		return
	}
	c.mu.Lock()
	for mask := c.nonEmptyMask; mask != 0; {
		lvl := bits.TrailingZeros64(mask)
		mask &= mask - 1
		list := &c.levels[lvl]
		for cur := list.head; cur != nil; {
			next := cur.next
			cur.prev, cur.next, cur.key = nil, nil, nil
			cur.unref()
			cur = next
		}
		*list = lruList{}
	}
	clear(c.entries)
	c.nonEmptyMask = 0
	c.used = 0
	c.mu.Unlock()
}

// setLimit 调整码块缓存的内存上限并O(1)单步淘汰超出预算的高频或最久未访问条目
// 入参: limit 新内存上限
func (c *regionBlockCache) setLimit(limit uint64) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.limit = limit
	if limit == 0 {
		for mask := c.nonEmptyMask; mask != 0; {
			lvl := bits.TrailingZeros64(mask)
			mask &= mask - 1
			list := &c.levels[lvl]
			for cur := list.head; cur != nil; {
				next := cur.next
				cur.prev, cur.next, cur.key = nil, nil, nil
				cur.unref()
				cur = next
			}
			*list = lruList{}
		}
		clear(c.entries)
		c.nonEmptyMask = 0
		c.used = 0
		return
	}
	for c.used > c.limit {
		if !c.evictHighestLocked(0) {
			break
		}
	}
}

// canAccept 在分配系数快照前O(1)预判指定级别和字节数的码块能否进入缓存
// 入参: level 分辨率级, payloadBytes 系数切片字节数
// 返回: bool 是否允许缓存
func (c *regionBlockCache) canAccept(level int, payloadBytes uint64) bool {
	if c == nil || level < 0 || level >= len(c.levels) {
		return false
	}
	cost := payloadBytes + cachedBlockEntryOverhead
	c.mu.Lock()
	defer c.mu.Unlock()
	if cost > c.limit {
		return false
	}
	if c.used+cost <= c.limit {
		return true
	}
	var reclaimable uint64
	for mask := c.nonEmptyMask & (^uint64(0) << uint(level)); mask != 0; {
		lvl := bits.TrailingZeros64(mask)
		mask &= mask - 1
		reclaimable += c.levels[lvl].bytes
		if c.used-reclaimable+cost <= c.limit {
			return true
		}
	}
	return false
}

// get 查询已缓存的码块快照并O(1)刷新分桶LRU访问序，同时递增并发引用计数
// 入参: block 码块键
// 返回: *cachedBlock 码块快照, bool 是否命中
func (c *regionBlockCache) get(block *packetBlock) (*cachedBlock, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.Lock()
	entry, ok := c.entries[block]
	if ok {
		entry.refs.Add(1)
		c.levels[entry.level].moveToFront(entry)
	}
	c.mu.Unlock()
	return entry, ok
}

// put 写入码块快照，未接纳时返回false，预算不足时按级别分桶O(1)淘汰高频旧条目且不驱逐更低频码块
// 入参: block 码块键, entry 码块快照
// 返回: bool 是否已纳入缓存
func (c *regionBlockCache) put(block *packetBlock, entry *cachedBlock) bool {
	if c == nil || entry == nil || entry.level < 0 || entry.level >= len(c.levels) {
		return false
	}
	cost := entry.bytes + cachedBlockEntryOverhead
	c.mu.Lock()
	defer c.mu.Unlock()
	if cost > c.limit {
		return false
	}
	if _, exists := c.entries[block]; exists {
		return false
	}
	if c.used+cost > c.limit {
		need := c.used + cost - c.limit
		var reclaimable uint64
		for mask := c.nonEmptyMask & (^uint64(0) << uint(entry.level)); mask != 0; {
			lvl := bits.TrailingZeros64(mask)
			mask &= mask - 1
			reclaimable += c.levels[lvl].bytes
			if reclaimable >= need {
				break
			}
		}
		if reclaimable < need {
			return false
		}
		for c.used+cost > c.limit {
			if !c.evictHighestLocked(entry.level) {
				return false
			}
		}
	}
	entry.key = block
	entry.refs.Store(1)
	c.levels[entry.level].pushFront(entry, cost)
	c.nonEmptyMask |= uint64(1) << uint(entry.level)
	c.entries[block] = entry
	c.used += cost
	return true
}

// clearTileCacheLocked 在持有stateMu状态下归还全部缓存瓦片的低频码块池化切片并清空缓存
func (d *Decoder) clearTileCacheLocked() {
	for i := range d.cache {
		if d.cache[i].tile != nil && d.cache[i].tile.blockCache != nil {
			d.cache[i].tile.blockCache.clear()
		}
	}
	d.cache = nil
}

// clearTileCache 在无其他并发解码在途时清空瓦片缓存，防止驱逐并发读调用正在使用的缓存索引
func (d *Decoder) clearTileCache() {
	d.stateMu.Lock()
	if d.activeDecodes <= 1 {
		d.clearTileCacheLocked()
	}
	d.stateMu.Unlock()
}

// tileCacheMemoryLocked 在持有stateMu状态下统计缓存条目、瓦片索引及低频码块缓存占用
// 返回: uint64 缓存内存字节数
func (d *Decoder) tileCacheMemoryLocked() uint64 {
	memory := uint64(cap(d.cache)) * 32
	for _, entry := range d.cache {
		if entry.tile != nil {
			memory += entry.tile.totalMemory()
		}
	}
	return memory
}

// tileCacheMemory 统计缓存条目、瓦片索引及低频码块缓存占用
// 返回: uint64 缓存内存字节数
func (d *Decoder) tileCacheMemory() uint64 {
	d.stateMu.Lock()
	memory := d.tileCacheMemoryLocked()
	d.stateMu.Unlock()
	return memory
}

// hasTileCache 检查当前是否存在瓦片缓存条目
// 返回: bool 是否有缓存
func (d *Decoder) hasTileCache() bool {
	d.stateMu.Lock()
	ok := len(d.cache) != 0
	d.stateMu.Unlock()
	return ok
}

// cachedTile 查找指定分辨率级已缓存的瓦片解码索引，未命中或分辨率不匹配返回nil
// 入参: index 瓦片索引, reduce 分辨率缩减级数
// 返回: *tileDecoding 瓦片索引
func (d *Decoder) cachedTile(index, reduce int) *tileDecoding {
	d.stateMu.Lock()
	defer d.stateMu.Unlock()
	if d.cacheReduce != reduce {
		return nil
	}
	for i := range d.cache {
		if d.cache[i].index == index {
			return d.cache[i].tile
		}
	}
	return nil
}

// prepareTileCache 保留当前区域的局部瓦片索引，缓存不超过64项及可用内存的八分之一；多并发解码在途时跳过缓存改写
// 入参: ctx 上下文, result 目标图像, reduce 分辨率缩减级数, limits 可用资源限制
// 返回: error 取消错误
func (d *Decoder) prepareTileCache(ctx context.Context, result *Raster, reduce int, limits Limits) error {
	if result.info.Bounds == result.extent {
		return ctx.Err()
	}
	d.stateMu.Lock()
	defer d.stateMu.Unlock()
	if d.activeDecodes > 1 {
		return ctx.Err()
	}
	if d.cacheReduce != reduce {
		d.clearTileCacheLocked()
		d.cacheReduce = reduce
	}
	var next [64]tileCache
	count := 0
	support := result.supportBounds()
	area := d.index.tileRange(support, reduce)
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			index := y*d.index.columns + x
			bounds := reduceBounds(d.index.tileBounds(index), reduce)
			if bounds.In(support) || !result.needsTile(bounds) {
				continue
			}
			if count == len(next) {
				d.clearTileCacheLocked()
				return nil
			}
			next[count].index = index
			for _, entry := range d.cache {
				if entry.index == index {
					next[count] = entry
					break
				}
			}
			count++
		}
	}
	budget := min(uint64(8<<20), limits.MaxMemoryBytes/8)
	capacity := max(count, cap(d.cache))
	metadata := uint64(capacity) * 32
	if count == 0 || budget <= metadata {
		d.clearTileCacheLocked()
		return nil
	}
	share := (budget - metadata) / uint64(count)
	for _, old := range d.cache {
		if old.tile == nil || old.tile.blockCache == nil {
			continue
		}
		kept := false
		for i := range count {
			if next[i].tile == old.tile {
				kept = true
				break
			}
		}
		if !kept {
			old.tile.blockCache.clear()
		}
	}
	for i := range next[:count] {
		if next[i].tile != nil {
			if next[i].tile.memory > share {
				if next[i].tile.blockCache != nil {
					next[i].tile.blockCache.clear()
				}
				next[i].tile = nil
				next[i].budget = share
			} else if next[i].tile.blockCache != nil {
				next[i].tile.blockCache.setLimit(share - next[i].tile.memory)
			} else if share > next[i].tile.memory+4096 {
				next[i].tile.blockCache = newRegionBlockCache(share - next[i].tile.memory)
			}
		}
	}
	if cap(d.cache) < count {
		d.cache = make([]tileCache, count)
	} else {
		clear(d.cache)
		d.cache = d.cache[:count]
	}
	copy(d.cache, next[:count])
	return nil
}

// decodeCachedTile 复用局部瓦片的包索引及低频码块缓存，索引超出预算时按目标区域解码
// 入参: ctx 上下文, index 瓦片索引, result 目标图像, reduce 分辨率缩减级数, limits 可用资源限制, pool 持久化工作池
// 返回: error 错误信息
func (d *Decoder) decodeCachedTile(ctx context.Context, index int, result *Raster, reduce int, limits Limits, pool *waveletPool) error {
	var tile *tileDecoding
	var needFill bool
	var fillBudget uint64
	d.stateMu.Lock()
	if d.cacheReduce == reduce {
		for i := range d.cache {
			if d.cache[i].index == index {
				totalBudget := min(uint64(8<<20), limits.MaxMemoryBytes/8)
				metadata := uint64(cap(d.cache)) * 32
				var budget uint64
				if totalBudget > metadata {
					budget = (totalBudget - metadata) / uint64(len(d.cache))
				}
				if d.cache[i].tile != nil {
					tile = d.cache[i].tile
					if d.activeDecodes <= 1 && tile.blockCache == nil && budget > tile.memory+4096 && result.info.Bounds != result.extent {
						tile.blockCache = newRegionBlockCache(budget - tile.memory)
					}
				} else if d.activeDecodes <= 1 && d.cache[i].budget < budget {
					d.cache[i].budget = budget
					needFill = true
					fillBudget = budget
				}
				break
			}
		}
	}
	d.stateMu.Unlock()
	if needFill {
		available := limits
		available.MaxMemoryBytes = fillBudget
		bounds := reduceBounds(d.index.tileBounds(index), reduce)
		prepared, err := d.prepareTileReduce(ctx, index, bounds, reduce, available)
		if err != nil {
			var limitErr *LimitError
			if !errors.As(err, &limitErr) {
				d.stateMu.Lock()
				for i := range d.cache {
					if d.cache[i].index == index {
						d.cache[i].budget = 0
						break
					}
				}
				d.stateMu.Unlock()
				return err
			}
		} else {
			if fillBudget > prepared.memory+4096 {
				prepared.blockCache = newRegionBlockCache(fillBudget - prepared.memory)
			}
			cached := false
			d.stateMu.Lock()
			if d.activeDecodes <= 1 && d.cacheReduce == reduce {
				for i := range d.cache {
					if d.cache[i].index == index && d.cache[i].tile == nil {
						d.cache[i].tile = prepared
						cached = true
						break
					}
				}
			}
			d.stateMu.Unlock()
			if !cached && prepared.blockCache != nil {
				defer prepared.blockCache.clear()
			}
			tile = prepared
		}
	}
	cacheMem := d.tileCacheMemory()
	if cacheMem >= limits.MaxMemoryBytes {
		return &LimitError{Resource: "tile cache memory", Limit: limits.MaxMemoryBytes, Required: cacheMem + 1}
	}
	limits.MaxMemoryBytes -= cacheMem
	if tile != nil {
		return d.reconstructTileWorkersReduce(ctx, tile, result, reduce, limits, d.options.Workers, pool)
	}
	return d.decodeTileWorkersReduce(ctx, index, result, reduce, limits, d.options.Workers, pool)
}

// alloc 从瓦片连续块切片分配指定容量，内存紧张时自动退化为精确容量
// 入参: n 所需区间槽位数, budget 内存预算
// 返回: []inputRange 独立容量切片, error 预算错误
func (a *packetPartArena) alloc(n int, budget *layoutBudget) ([]inputRange, error) {
	if len(a.slab) < n {
		chunk := max(n, 512)
		if budget != nil {
			if err := budget.add(uint64(chunk), 16); err != nil {
				chunk = n
				if err := budget.add(uint64(chunk), 16); err != nil {
					return nil, err
				}
			}
		}
		a.slab = make([]inputRange, chunk)
	}
	res := a.slab[:n:n]
	a.slab = a.slab[n:]
	return res, nil
}
