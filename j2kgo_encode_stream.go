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
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"sync"
)

// encodedTilePartMemory 单个瓦片分段索引的内存预算，不含PLT和PPT缓冲
const encodedTilePartMemory = 120

// tileLengthEntries 每条记录占六字节时，单个TLM标记段的最大记录数
const tileLengthEntries = (65535 - 4) / 6

// errStageOverflow 表示单遍主头回填暂存超出可用内存预算，须回退两遍流式编码
var errStageOverflow = errors.New("stage buffer limit exceeded")

// encodingSource 按需提供瓦片样本及库内样本缓冲的字节数
type encodingSource func(index int, limits Limits) (*Raster, uint64, error)

// stagedBuffer 在内存预算内暂存单遍编码产生的瓦片字节流
type stagedBuffer struct {
	data  []byte
	limit uint64
}

// tileJobResult 保存并行编码单个瓦片的产出或错误
type tileJobResult struct {
	data encodedTileData
	err  error
}

// encodedTilePart 保存瓦片分段的长度、数据包数量及PLT和PPT数据
type encodedTilePart struct {
	length  uint64
	packets uint64
	headers uint64
	table   packetLengthEncoding
	packed  packedHeaderEncoding
}

// encodedPPMPart 保存并行瓦片单个分段的PPM包头总长与包头切片列表
type encodedPPMPart struct {
	total   uint64
	headers [][]byte
}

// encodedTileData 保存单个瓦片独立序列化后的码流与主头索引信息
type encodedTileData struct {
	data      []byte
	parts     []encodedTilePart
	plmGroups [][]byte
	ppmParts  []encodedPPMPart
}

// tileLengthEncoding 保存瓦片分段长度表及当前记录位置
type tileLengthEncoding struct {
	data    []byte
	count   int
	next    int
	collect bool
}

// mainPacketLengthEncoding 保存PLM长度表及预编码和输出时的读写位置
type mainPacketLengthEncoding struct {
	data     []byte
	payload  int
	markers  int
	position int
	collect  bool
}

// mainPacketHeaderEncoding 保存PPM包头及预编码和输出时的读写状态
type mainPacketHeaderEncoding struct {
	data      []byte
	payload   int
	markers   int
	position  int
	remaining uint64
	first     bool
	collect   bool
}

// encodeImage 写入主头、瓦片及结束标记，优先单遍编码回填TLM/PLM/PPM主头并在预算紧张时回退两遍流式输出
// 入参: ctx 上下文, output 输出流, plan 编码参数, source 瓦片样本来源
// 返回: error 错误信息
func encodeImage(ctx context.Context, output io.Writer, plan encodingPlan, source encodingSource) error {
	if err := plan.prepareLayerBudgets(ctx); err != nil {
		return err
	}
	lengths, err := plan.prepareTileLengths(ctx)
	if err != nil {
		return err
	}
	var packets *mainPacketLengthEncoding
	if plan.plm {
		if plan.limits.MaxMemoryBytes <= 64 {
			return &LimitError{Resource: "encoded PLM memory", Limit: plan.limits.MaxMemoryBytes, Required: 65}
		}
		plan.limits.MaxMemoryBytes -= 64
		packets = &mainPacketLengthEncoding{collect: true}
	}
	var headers *mainPacketHeaderEncoding
	if plan.ppm {
		if plan.limits.MaxMemoryBytes <= 64 {
			return &LimitError{Resource: "encoded PPM memory", Limit: plan.limits.MaxMemoryBytes, Required: 65}
		}
		plan.limits.MaxMemoryBytes -= 64
		headers = &mainPacketHeaderEncoding{collect: true}
	}
	w := codestreamWriter{ctx: ctx, w: output}
	if err := w.header(plan); err != nil {
		return err
	}
	plan.headerBytes = w.written + 2
	if lengths != nil {
		plan.headerBytes += uint64(len(lengths.data))
	}
	if lengths == nil && packets == nil && headers == nil {
		if err := w.tiles(plan, source); err != nil {
			return err
		}
		return w.marker(markerEOC, nil)
	}
	if lengths != nil && packets == nil && headers == nil {
		if seeker, ok := output.(io.WriteSeeker); ok {
			if tlmPos, seekErr := seeker.Seek(0, io.SeekCurrent); seekErr == nil {
				if err := w.write(lengths.data); err != nil {
					return err
				}
				w.tileLengths = lengths
				if err := w.tiles(plan, source); err != nil {
					return err
				}
				if lengths.next != lengths.count {
					return FormatError("encoded TLM tile-part count")
				}
				if err := w.marker(markerEOC, nil); err != nil {
					return err
				}
				endPos, err := seeker.Seek(0, io.SeekCurrent)
				if err != nil {
					return err
				}
				if _, err := seeker.Seek(tlmPos, io.SeekStart); err != nil {
					return err
				}
				if err := w.write(lengths.data); err != nil {
					return err
				}
				if _, err := seeker.Seek(endPos, io.SeekStart); err != nil {
					return err
				}
				return ctx.Err()
			}
		}
	}
	stageLimit := plan.limits.MaxMemoryBytes / 2
	if stageLimit >= 4096 {
		staged := &stagedBuffer{limit: stageLimit}
		stageWriter := codestreamWriter{ctx: ctx, w: staged, tileLengths: lengths, packetLengths: packets, packetHeaders: headers}
		stageErr := stageWriter.tiles(plan, source)
		if stageErr == nil {
			if lengths != nil {
				if lengths.next != lengths.count {
					return FormatError("encoded TLM tile-part count")
				}
				if err := w.write(lengths.data); err != nil {
					return err
				}
			}
			if packets != nil {
				if err := w.write(packets.data); err != nil {
					return err
				}
			}
			if headers != nil {
				if headers.first || headers.remaining != 0 || headers.payload < 4 {
					return FormatError("incomplete encoded PPM headers")
				}
				if err := w.write(headers.data); err != nil {
					return err
				}
			}
			if err := w.write(staged.data); err != nil {
				return err
			}
			return w.marker(markerEOC, nil)
		}
		var limitErr *LimitError
		if !errors.Is(stageErr, errStageOverflow) && !(len(staged.data) > 0 && errors.As(stageErr, &limitErr)) {
			return stageErr
		}
		staged = nil
		if lengths != nil {
			lengths.next, lengths.collect = 0, true
		}
		if packets != nil {
			*packets = mainPacketLengthEncoding{collect: true}
		}
		if headers != nil {
			*headers = mainPacketHeaderEncoding{collect: true}
		}
	}
	measure := codestreamWriter{ctx: ctx, w: io.Discard, tileLengths: lengths, packetLengths: packets, packetHeaders: headers, measureOnly: true}
	if err := measure.tiles(plan, source); err != nil {
		return err
	}
	if lengths != nil {
		if lengths.next != lengths.count {
			return FormatError("encoded TLM tile-part count")
		}
		if err := w.write(lengths.data); err != nil {
			return err
		}
		lengths.next, lengths.collect = 0, false
		w.tileLengths = lengths
	}
	if packets != nil {
		if err := w.write(packets.data); err != nil {
			return err
		}
		packets.collect, packets.payload, packets.position = false, 0, 0
		w.packetLengths = packets
	}
	if headers != nil {
		if headers.first || headers.remaining != 0 || headers.payload < 4 {
			return FormatError("incomplete encoded PPM headers")
		}
		if err := w.write(headers.data); err != nil {
			return err
		}
		headers.collect, headers.payload, headers.position = false, 0, 0
		w.packetHeaders = headers
	}
	if err := w.tiles(plan, source); err != nil {
		return err
	}
	if lengths != nil && lengths.next != lengths.count {
		return FormatError("encoded TLM tile-part count")
	}
	if packets != nil && packets.position != len(packets.data) {
		return FormatError("encoded PLM tile-part count")
	}
	if headers != nil && (headers.first || headers.remaining != 0 || headers.position != len(headers.data)) {
		return FormatError("encoded PPM tile-part count")
	}
	return w.marker(markerEOC, nil)
}

// estimateEncodeTileMemory 估算单个瓦片并行编码及序列化所需的峰值内存
// 入参: plan 编码参数, index 瓦片索引
// 返回: uint64 估算字节数
func estimateEncodeTileMemory(plan encodingPlan, index int) uint64 {
	bounds := plan.tileBounds(index)
	pixels := uint64(bounds.Dx()) * uint64(bounds.Dy())
	comps := uint64(len(plan.info.Components))
	activeComp := min(uint64(3), comps)
	return pixels*activeComp*10 + pixels*comps*2 + uint64(max(bounds.Dx(), bounds.Dy()))*128 + 524288
}

// newTileLengthEncoding 创建TLM长度表，使用两字节瓦片编号和四字节分段长度
// 入参: count 分段总数, memory 可用内存字节数
// 返回: *tileLengthEncoding 分段长度表, error 错误信息
func newTileLengthEncoding(count int, memory uint64) (*tileLengthEncoding, error) {
	if count < 1 {
		return nil, FormatError("encoded TLM tile-part count")
	}
	if count > tileLengthEntries*256 {
		return nil, &LimitError{Resource: "encoded TLM entries", Limit: tileLengthEntries * 256, Required: uint64(count)}
	}
	markers := (count-1)/tileLengthEntries + 1
	size := 6 * (count + markers)
	if uint64(size)+48 >= memory {
		return nil, &LimitError{Resource: "encoded TLM memory", Limit: memory, Required: uint64(size) + 49}
	}
	result := &tileLengthEncoding{data: make([]byte, size), count: count, collect: true}
	for offset, index, remaining := 0, 0, count; remaining > 0; index++ {
		entries := min(remaining, tileLengthEntries)
		data := result.data[offset:]
		binary.BigEndian.PutUint16(data, markerTLM)
		binary.BigEndian.PutUint16(data[2:], uint16(4+6*entries))
		data[4], data[5] = byte(index), 0x60
		offset += 6 + 6*entries
		remaining -= entries
	}
	return result, nil
}

// appendMainPacketLength 按七位分组追加包长，同一瓦片分段的包长编码不得超过255字节
// 入参: group 当前瓦片分段的包长编码, length 数据包字节数
// 返回: []byte 追加后的包长编码, error 错误信息
func appendMainPacketLength(group []byte, length uint64) ([]byte, error) {
	count := max(1, (bits.Len64(length)+6)/7)
	if len(group)+count > 255 {
		return group, &LimitError{Resource: "PLM tile-part bytes", Limit: 255, Required: uint64(len(group) + count)}
	}
	for i := range count {
		value := byte(length >> (7 * (count - i - 1)) & 127)
		if i != count-1 {
			value |= 128
		}
		group = append(group, value)
	}
	return group, nil
}

// Write 追加瓦片字节流，超出暂存预算时返回errStageOverflow
// 入参: p 待写入字节
// 返回: int 写入字节数, error 错误信息
func (b *stagedBuffer) Write(p []byte) (int, error) {
	if uint64(len(p)) > b.limit || uint64(len(b.data)) > b.limit-uint64(len(p)) {
		return 0, errStageOverflow
	}
	b.data = append(b.data, p...)
	return len(p), nil
}

// tileAvailableMemory 扣除主头长度表、集中包头及单遍暂存已占用的内存预算
// 入参: limit 初始可用内存上限
// 返回: uint64 剩余可用内存, error 超限错误
func (w *codestreamWriter) tileAvailableMemory(limit uint64) (uint64, error) {
	if w.packetLengths != nil {
		memory := uint64(cap(w.packetLengths.data))
		if memory >= limit {
			return 0, &LimitError{Resource: "encoded PLM memory", Limit: limit, Required: memory + 1}
		}
		limit -= memory
	}
	if w.packetHeaders != nil {
		memory := uint64(cap(w.packetHeaders.data))
		if memory >= limit {
			return 0, &LimitError{Resource: "encoded PPM memory", Limit: limit, Required: memory + 1}
		}
		limit -= memory
	}
	if staged, ok := w.w.(*stagedBuffer); ok {
		memory := uint64(cap(staged.data))
		if memory >= limit {
			return 0, errStageOverflow
		}
		limit -= memory
	}
	return limit, nil
}

// commitTile 按瓦片顺序提交并行编码产生的TLM、PLM、PPM元数据与码流字节
// 入参: res 瓦片序列化数据, index 瓦片索引, limit 当前可用内存上限
// 返回: error 错误信息
func (w *codestreamWriter) commitTile(res encodedTileData, index int, limit uint64) error {
	budget := layoutBudget{limit: limit}
	if w.tileLengths != nil {
		if err := w.tileLengths.record(index, res.parts); err != nil {
			return err
		}
	}
	if w.packetLengths != nil {
		for _, group := range res.plmGroups {
			if err := w.packetLengths.record(group, &budget); err != nil {
				return err
			}
		}
	}
	if w.packetHeaders != nil {
		for _, part := range res.ppmParts {
			if err := w.packetHeaders.begin(part.total, &budget); err != nil {
				return err
			}
			for _, hdr := range part.headers {
				if err := w.packetHeaders.append(hdr, &budget); err != nil {
					return err
				}
			}
		}
	}
	if !w.measureOnly {
		return w.write(res.data)
	}
	return nil
}

// tiles 编码全部瓦片，多瓦片在预算内启用有界滑动窗口并行并严格保序输出
// 入参: plan 编码参数, source 瓦片样本来源
// 返回: error 错误信息
func (w *codestreamWriter) tiles(plan encodingPlan, source encodingSource) error {
	tileCount := plan.columns * plan.rows
	workers := resolveWorkers(plan.workers)
	if tileCount >= 2 && workers >= 2 {
		avail, err := w.tileAvailableMemory(plan.limits.MaxMemoryBytes)
		if err != nil {
			return err
		}
		est := estimateEncodeTileMemory(plan, 0)
		tileWorkers := min(workers, tileCount)
		if est > 0 {
			tileWorkers = min(tileWorkers, int(avail/est))
		}
		if tileWorkers >= 2 {
			return w.tilesParallel(plan, source, tileCount, tileWorkers, max(1, workers/tileWorkers))
		}
	}
	pool := acquireWaveletPool(workers)
	defer releaseWaveletPool(pool)
	return w.tilesSerialFrom(plan, source, 0, pool)
}

// tilesSerialFrom 从指定瓦片序号起串行读取并编码剩余瓦片，复用小波工作池
// 入参: plan 编码参数, source 瓦片样本来源, start 起始瓦片序号, pool 可复用小波工作池
// 返回: error 错误信息
func (w *codestreamWriter) tilesSerialFrom(plan encodingPlan, source encodingSource, start int, pool *waveletPool) error {
	tileCount := plan.columns * plan.rows
	for index := start; index < tileCount; index++ {
		if err := w.ctx.Err(); err != nil {
			return err
		}
		local := plan.tilePlan(index)
		avail, err := w.tileAvailableMemory(local.limits.MaxMemoryBytes)
		if err != nil {
			return err
		}
		local.limits.MaxMemoryBytes = avail
		raster, memory, err := source(index, local.limits)
		if err != nil {
			return fmt.Errorf("read tile %d: %w", index, err)
		}
		if memory >= local.limits.MaxMemoryBytes {
			return &LimitError{Resource: "image tile memory", Limit: local.limits.MaxMemoryBytes, Required: memory + 1}
		}
		local.limits.MaxMemoryBytes -= memory
		if err := w.tile(raster, local, index, pool); err != nil {
			return fmt.Errorf("encode tile %d: %w", index, err)
		}
	}
	return w.ctx.Err()
}

// tilesParallel 使用有界环形滑动窗口并行编码瓦片并严格按序号提交输出，预算不足时无缝回退串行
// 入参: plan 编码参数, source 瓦片样本来源, tileCount 瓦片总数, tileWorkers 并行瓦片数, innerWorkers 单瓦片内并发数
// 返回: error 错误信息
func (w *codestreamWriter) tilesParallel(plan encodingPlan, source encodingSource, tileCount, tileWorkers, innerWorkers int) error {
	avail, err := w.tileAvailableMemory(plan.limits.MaxMemoryBytes)
	if err != nil {
		return err
	}
	perTileBudget := avail / uint64(tileWorkers)
	if _, isStaged := w.w.(*stagedBuffer); isStaged {
		perTileBudget = avail / uint64(tileWorkers+1)
	}
	child, cancel := context.WithCancel(w.ctx)
	defer cancel()
	window := tileWorkers
	slots := make([]chan tileJobResult, window)
	for i := range slots {
		slots[i] = make(chan tileJobResult, 1)
	}
	jobs := make(chan int, window)
	needPLM := w.packetLengths != nil
	needPPM := w.packetHeaders != nil
	measureOnly := w.measureOnly
	var sourceMu sync.Mutex
	var wg sync.WaitGroup
	wg.Add(tileWorkers)
	for range tileWorkers {
		go func() {
			defer wg.Done()
			localPool := acquireWaveletPool(innerWorkers)
			defer releaseWaveletPool(localPool)
			for idx := range jobs {
				if err := child.Err(); err != nil {
					slots[idx%window] <- tileJobResult{err: err}
					continue
				}
				local := plan.tilePlan(idx)
				local.limits.MaxMemoryBytes = min(local.limits.MaxMemoryBytes, perTileBudget)
				sourceMu.Lock()
				raster, memory, readErr := source(idx, local.limits)
				sourceMu.Unlock()
				if readErr != nil {
					slots[idx%window] <- tileJobResult{err: fmt.Errorf("read tile %d: %w", idx, readErr)}
					continue
				}
				if memory >= local.limits.MaxMemoryBytes {
					slots[idx%window] <- tileJobResult{err: &LimitError{Resource: "image tile memory", Limit: local.limits.MaxMemoryBytes, Required: memory + 1}}
					continue
				}
				local.limits.MaxMemoryBytes -= memory
				encodedTile, encErr := buildTileEncoding(child, raster, local, idx, innerWorkers, localPool)
				if encErr != nil {
					slots[idx%window] <- tileJobResult{err: fmt.Errorf("encode tile %d: %w", idx, encErr)}
					continue
				}
				data, serErr := encodedTile.serialize(child, local, idx, needPLM, needPPM, measureOnly)
				if serErr != nil {
					slots[idx%window] <- tileJobResult{err: fmt.Errorf("encode tile %d: %w", idx, serErr)}
					continue
				}
				slots[idx%window] <- tileJobResult{data: data}
			}
		}()
	}
	submitted := min(window, tileCount)
	for idx := range submitted {
		jobs <- idx
	}
	for next := 0; next < tileCount; next++ {
		res := <-slots[next%window]
		if res.err != nil {
			cancel()
			close(jobs)
			wg.Wait()
			var limitErr *LimitError
			if w.ctx.Err() == nil && errors.As(res.err, &limitErr) {
				pool := acquireWaveletPool(resolveWorkers(plan.workers))
				defer releaseWaveletPool(pool)
				return w.tilesSerialFrom(plan, source, next, pool)
			}
			return res.err
		}
		commitAvail, availErr := w.tileAvailableMemory(plan.limits.MaxMemoryBytes)
		if availErr != nil {
			cancel()
			close(jobs)
			wg.Wait()
			return availErr
		}
		if err := w.commitTile(res.data, next, commitAvail); err != nil {
			cancel()
			close(jobs)
			wg.Wait()
			return err
		}
		if submitted < tileCount {
			jobs <- submitted
			submitted++
		}
	}
	close(jobs)
	wg.Wait()
	return w.ctx.Err()
}

// roiHeaderSize 计算首个瓦片分段中ROI标记的总字节数
// 返回: uint64 字节数
func (t *tileEncoding) roiHeaderSize() uint64 {
	var length uint64
	for _, layout := range t.layouts {
		if layout.roi != 0 {
			length += 7
			if len(t.layouts) > 256 {
				length++
			}
		}
	}
	return length
}

// measureTileParts 统计瓦片分段长度，按编码选项处理长度表和集中包头的开销
// 入参: ctx 上下文, plan 编码参数, main PLM长度表，nil时跳过记录和核对, plmOut 并行收集PLM分组的切片指针，nil时不收集
// 返回: []encodedTilePart 分段索引，使用后须调用releaseTileParts归还预算, int 最大包头字节数, error 错误信息
func (t *tileEncoding) measureTileParts(ctx context.Context, plan encodingPlan, main *mainPacketLengthEncoding, plmOut *[][]byte) ([]encodedTilePart, int, error) {
	parts, err := appendBudgeted(nil, encodedTilePart{length: 14 + t.roiHeaderSize() + plan.parameterBytes}, &t.budget, encodedTilePartMemory)
	if err != nil {
		return nil, 0, err
	}
	collectPLM := main != nil || plmOut != nil
	var buffer [255]byte
	group := buffer[:0]
	flushGroup := func() error {
		if main != nil {
			if err := main.record(group, &t.budget); err != nil {
				return err
			}
		}
		if plmOut != nil {
			if err := t.budget.add(uint64(len(group))+24, 1); err != nil {
				return err
			}
			copied := make([]byte, len(group))
			copy(copied, group)
			*plmOut = append(*plmOut, copied)
		}
		group = buffer[:0]
		return nil
	}
	_, maximum, err := t.measurePackets(ctx, plan, func(length uint64, header int) error {
		if plan.partPackets > 0 && parts[len(parts)-1].packets == uint64(plan.partPackets) {
			if len(parts) == 255 {
				return &LimitError{Resource: "encoded tile-parts", Limit: 255, Required: 256}
			}
			if collectPLM {
				if err := flushGroup(); err != nil {
					return err
				}
			}
			var err error
			parts, err = appendBudgeted(parts, encodedTilePart{length: 14}, &t.budget, encodedTilePartMemory)
			if err != nil {
				return err
			}
		}
		part := &parts[len(parts)-1]
		if plan.ppt || plan.ppm {
			length -= uint64(header)
		}
		part.headers += uint64(header)
		if collectPLM {
			var err error
			group, err = appendMainPacketLength(group, length)
			if err != nil {
				return err
			}
		}
		if plan.plt {
			before := part.table.length
			if err := part.table.add(length, &t.budget); err != nil {
				return err
			}
			length += part.table.length - before
		}
		if plan.ppt {
			before := part.packed.length
			if _, err := part.packed.add(header); err != nil {
				return err
			}
			length += part.packed.length - before
		}
		length, err := checkTotal("encoded tile-part", part.length, length, math.MaxUint32)
		if err != nil {
			return err
		}
		part.length = length
		part.packets++
		return nil
	})
	if err == nil && collectPLM {
		err = flushGroup()
	}
	if err != nil {
		t.releaseTileParts(parts)
		return nil, 0, err
	}
	return parts, maximum, nil
}

// releaseTileParts 归还分段索引、长度表及集中包头的内存预算
// 入参: parts 瓦片分段信息
func (t *tileEncoding) releaseTileParts(parts []encodedTilePart) {
	for _, part := range parts {
		t.budget.used -= uint64(cap(part.table.data)) + uint64(cap(part.packed.data))
	}
	t.budget.used -= uint64(cap(parts)) * encodedTilePartMemory
}

// write 按渐进顺序写入瓦片分段，保留跨分段的包头状态及包序号
// 入参: w 码流写入器, plan 编码参数, index 瓦片序号
// 返回: error 错误信息
func (t *tileEncoding) write(w *codestreamWriter, plan encodingPlan, index int) error {
	parts, headerSize, err := t.measureTileParts(w.ctx, plan, w.packetLengths, nil)
	if err != nil {
		return err
	}
	defer t.releaseTileParts(parts)
	if w.tileLengths != nil {
		if err := w.tileLengths.record(index, parts); err != nil {
			return err
		}
	}
	if w.measureOnly && w.packetHeaders == nil {
		return nil
	}
	if err := t.budget.add(uint64(headerSize), 1); err != nil {
		return err
	}
	defer func() { t.budget.used -= uint64(headerSize) }()
	header := make([]byte, 0, headerSize)
	if w.packetHeaders != nil {
		if err := t.packMainHeaders(w.ctx, plan, parts, header, w.packetHeaders); err != nil {
			return err
		}
	}
	if w.measureOnly {
		return nil
	}
	return t.writeBody(w, plan, index, parts, header)
}

// serialize 将单个瓦片独立序列化到内存缓冲并收集TLM、PLM、PPM主头数据供按序提交
// 入参: ctx 上下文, plan 编码参数, index 瓦片序号, needPLM 是否收集PLM, needPPM 是否收集PPM, measureOnly 是否仅统计主头
// 返回: encodedTileData 瓦片序列化结果, error 错误信息
func (t *tileEncoding) serialize(ctx context.Context, plan encodingPlan, index int, needPLM, needPPM, measureOnly bool) (encodedTileData, error) {
	var plmGroups [][]byte
	var plmPtr *[][]byte
	if needPLM {
		plmPtr = &plmGroups
	}
	parts, headerSize, err := t.measureTileParts(ctx, plan, nil, plmPtr)
	if err != nil {
		return encodedTileData{}, err
	}
	defer t.releaseTileParts(parts)
	slim := make([]encodedTilePart, len(parts))
	var totalBytes uint64
	for i, p := range parts {
		slim[i] = encodedTilePart{length: p.length, packets: p.packets, headers: p.headers}
		totalBytes += p.length
	}
	if measureOnly && !needPPM {
		return encodedTileData{parts: slim, plmGroups: plmGroups}, nil
	}
	if err := t.budget.add(uint64(headerSize), 1); err != nil {
		return encodedTileData{}, err
	}
	defer func() { t.budget.used -= uint64(headerSize) }()
	header := make([]byte, 0, headerSize)
	var ppmParts []encodedPPMPart
	if needPPM {
		ppmParts, err = t.collectMainHeaders(ctx, plan, parts, header)
		if err != nil {
			return encodedTileData{}, err
		}
	}
	if measureOnly {
		return encodedTileData{parts: slim, plmGroups: plmGroups, ppmParts: ppmParts}, nil
	}
	if err := t.budget.add(totalBytes, 1); err != nil {
		return encodedTileData{}, err
	}
	buf := bytes.NewBuffer(make([]byte, 0, int(totalBytes)))
	localWriter := codestreamWriter{ctx: ctx, w: buf}
	if err := t.writeBody(&localWriter, plan, index, parts, header); err != nil {
		return encodedTileData{}, err
	}
	return encodedTileData{data: buf.Bytes(), parts: slim, plmGroups: plmGroups, ppmParts: ppmParts}, nil
}

// collectMainHeaders 按瓦片分段收集PPM包头字节切片供主Goroutine顺序写入
// 入参: ctx 上下文, plan 编码参数, parts 分段索引, header 可复用包头缓冲
// 返回: []encodedPPMPart 分段PPM包头列表, error 错误信息
func (t *tileEncoding) collectMainHeaders(ctx context.Context, plan encodingPlan, parts []encodedTilePart, header []byte) ([]encodedPPMPart, error) {
	result := make([]encodedPPMPart, len(parts))
	for i := range parts {
		result[i].total = parts[i].headers
		result[i].headers = make([][]byte, 0, int(parts[i].packets))
	}
	part, packets := 0, uint64(0)
	err := t.walkPackets(ctx, plan, func(packet packetAddress) error {
		if packets == parts[part].packets {
			part++
			packets = 0
		}
		packets++
		writer := packetWriter{data: header[:0]}
		if err := t.packetHeader(&writer, packet.area, packet.layer); err != nil {
			return err
		}
		if plan.eph {
			writer.data = append(writer.data, 0xff, 0x92)
		}
		if err := t.budget.add(uint64(len(writer.data))+24, 1); err != nil {
			return err
		}
		copied := make([]byte, len(writer.data))
		copy(copied, writer.data)
		result[part].headers = append(result[part].headers, copied)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return result, nil
}

// writeBody 将瓦片各分段头与数据包体按渐进顺序写入指定码流写入器
// 入参: w 码流写入器, plan 编码参数, index 瓦片序号, parts 分段索引, header 可复用包头缓冲
// 返回: error 错误信息
func (t *tileEncoding) writeBody(w *codestreamWriter, plan encodingPlan, index int, parts []encodedTilePart, header []byte) error {
	if plan.ppt {
		if err := t.packHeaders(w.ctx, plan, parts, header); err != nil {
			return err
		}
	}
	if err := t.partHeader(w, plan, index, 0, len(parts), parts[0]); err != nil {
		return err
	}
	part, packets, sequence := 0, uint64(0), uint16(0)
	return t.walkPackets(w.ctx, plan, func(packet packetAddress) error {
		if packets == parts[part].packets {
			part++
			packets = 0
			if err := t.partHeader(w, plan, index, part, len(parts), parts[part]); err != nil {
				return err
			}
		}
		packets++
		if plan.sop {
			var data [2]byte
			binary.BigEndian.PutUint16(data[:], sequence)
			if err := w.shortMarker(markerSOP, data[:]); err != nil {
				return err
			}
		}
		sequence++
		if !plan.ppt && !plan.ppm {
			writer := packetWriter{data: header[:0]}
			if err := t.packetHeader(&writer, packet.area, packet.layer); err != nil {
				return err
			}
			if err := w.write(writer.data); err != nil {
				return err
			}
			if plan.eph {
				if err := w.marker(markerEPH, nil); err != nil {
					return err
				}
			}
		}
		for _, band := range packet.area.bands {
			for i := range band.blocks {
				if err := t.contribution(&band.blocks[i], packet.layer, func(segment blockSegment) error { return w.write(segment.data) }); err != nil {
					return err
				}
			}
		}
		return nil
	})
}

// partHeader 写入瓦片分段头，首段包含专用编码及ROI参数
// 入参: w 码流写入器, plan 编码参数, tile 瓦片索引, part 分段索引, count 分段总数, encoded 分段信息
// 返回: error 错误信息
func (t *tileEncoding) partHeader(w *codestreamWriter, plan encodingPlan, tile, part, count int, encoded encodedTilePart) error {
	var data [8]byte
	binary.BigEndian.PutUint16(data[:2], uint16(tile))
	binary.BigEndian.PutUint32(data[2:6], uint32(encoded.length))
	data[6], data[7] = byte(part), byte(count)
	if err := w.shortMarker(markerSOT, data[:]); err != nil {
		return err
	}
	if part == 0 {
		if plan.parameterBytes != 0 {
			if err := w.codingHeader(plan); err != nil {
				return err
			}
		}
		for c, layout := range t.layouts {
			if layout.roi == 0 {
				continue
			}
			var buffer [4]byte
			region := appendComponentIndex(buffer[:0], c, len(t.layouts))
			region = append(region, 0, layout.roi)
			if err := w.shortMarker(markerRGN, region); err != nil {
				return err
			}
		}
	}
	if err := w.write(encoded.table.data); err != nil {
		return err
	}
	if err := w.write(encoded.packed.data); err != nil {
		return err
	}
	return w.marker(markerSOD, nil)
}

// packHeaders 为各瓦片分段生成PPT数据，缓冲占用计入瓦片内存预算
// 入参: ctx 上下文, plan 编码参数, parts 分段索引, header 可复用包头缓冲
// 返回: error 错误信息
func (t *tileEncoding) packHeaders(ctx context.Context, plan encodingPlan, parts []encodedTilePart, header []byte) error {
	for i := range parts {
		if err := ctx.Err(); err != nil {
			return err
		}
		size := parts[i].packed.length
		if err := t.budget.add(size, 1); err != nil {
			return err
		}
		parts[i].packed = packedHeaderEncoding{data: make([]byte, 0, int(size))}
	}
	part, packets := 0, uint64(0)
	return t.walkPackets(ctx, plan, func(packet packetAddress) error {
		if packets == parts[part].packets {
			part++
			packets = 0
		}
		packets++
		writer := packetWriter{data: header[:0]}
		if err := t.packetHeader(&writer, packet.area, packet.layer); err != nil {
			return err
		}
		if plan.eph {
			writer.data = append(writer.data, 0xff, 0x92)
		}
		return parts[part].packed.append(writer.data)
	})
}

// prepareTileLengths 统计瓦片分段数量并分配长度表，未启用TLM时返回nil
// 入参: ctx 上下文
// 返回: *tileLengthEncoding 分段长度表, error 错误信息
func (p *encodingPlan) prepareTileLengths(ctx context.Context) (*tileLengthEncoding, error) {
	if !p.tlm {
		return nil, nil
	}
	var count uint64
	for tile := 0; tile < p.columns*p.rows; tile++ {
		local := p.tilePlan(tile)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var cost tileLayerCost
		if p.tileCosts != nil {
			cost = p.tileCosts[tile]
		} else {
			var err error
			cost, err = local.tileLayerCost(ctx, tile)
			if err != nil {
				return nil, err
			}
		}
		packets, err := checkedProduct("packet count", cost.packets, uint64(local.layerCount), math.MaxUint64)
		if err != nil {
			return nil, err
		}
		parts := uint64(1)
		if local.partPackets > 0 && packets > 0 {
			parts = (packets-1)/uint64(local.partPackets) + 1
		}
		if parts > 255 {
			return nil, &LimitError{Resource: "encoded tile-parts", Limit: 255, Required: parts}
		}
		count, err = checkTotal("encoded TLM entries", count, parts, tileLengthEntries*256)
		if err != nil {
			return nil, err
		}
	}
	result, err := newTileLengthEncoding(int(count), p.limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	p.limits.MaxMemoryBytes -= uint64(len(result.data)) + 48
	return result, nil
}

// record 预编码时记录瓦片编号和分段长度，输出时核对是否一致
// 入参: tile 瓦片编号, parts 瓦片分段信息
// 返回: error 错误信息
func (e *tileLengthEncoding) record(tile int, parts []encodedTilePart) error {
	if tile < 0 || tile > 65534 || len(parts) > e.count-e.next {
		return FormatError("encoded TLM tile index or count")
	}
	for _, part := range parts {
		if part.length < 14 || part.length > math.MaxUint32 {
			return FormatError("encoded TLM tile-part length")
		}
		offset := 6 * (e.next + 1 + e.next/tileLengthEntries)
		data := e.data[offset : offset+6]
		if e.collect {
			binary.BigEndian.PutUint16(data, uint16(tile))
			binary.BigEndian.PutUint32(data[2:], uint32(part.length))
		} else if binary.BigEndian.Uint16(data) != uint16(tile) || binary.BigEndian.Uint32(data[2:]) != uint32(part.length) {
			return FormatError("tile-part changed between encoding passes")
		}
		e.next++
	}
	return nil
}

// record 预编码时记录数据包长度，输出时核对是否一致
// 入参: group 当前瓦片分段的包长编码, budget 编码内存预算
// 返回: error 错误信息
func (p *mainPacketLengthEncoding) record(group []byte, budget *layoutBudget) error {
	if len(group) > 255 {
		return &LimitError{Resource: "PLM tile-part bytes", Limit: 255, Required: uint64(len(group))}
	}
	if !p.collect {
		position, payload := p.position, p.payload
		for i := 0; i <= len(group); i++ {
			if payload == 0 {
				if len(p.data)-position < 6 {
					return FormatError("encoded PLM tile-part count")
				}
				payload = int(binary.BigEndian.Uint16(p.data[position+2:])) - 3
				position += 5
			}
			value := byte(len(group))
			if i > 0 {
				value = group[i-1]
			}
			if payload < 1 || position >= len(p.data) || p.data[position] != value {
				return FormatError("packet lengths changed between encoding passes")
			}
			position++
			payload--
		}
		p.position, p.payload = position, payload
		return nil
	}
	var buffer [266]byte
	offset, head, payload, markers := 0, -1, p.payload, p.markers
	previousPayload := p.payload
	finish := func() {
		if head < 0 {
			previousPayload = payload
		} else {
			binary.BigEndian.PutUint16(buffer[head+2:], uint16(payload+3))
		}
	}
	start := func() error {
		if markers == 256 {
			return &LimitError{Resource: "encoded PLM markers", Limit: 256, Required: 257}
		}
		finish()
		head = offset
		binary.BigEndian.PutUint16(buffer[offset:], markerPLM)
		buffer[offset+4] = byte(markers)
		offset += 5
		markers++
		payload = 0
		return nil
	}
	for first, i := true, 0; first || i < len(group); first = false {
		end := i
		for end < len(group) {
			value := group[end]
			end++
			if value&128 == 0 {
				break
			}
		}
		if end > i && group[end-1]&128 != 0 {
			return FormatError("incomplete PLM packet length")
		}
		size := end - i
		if first {
			size++
		}
		if markers == 0 || size > packetLengthPayload-payload {
			if err := start(); err != nil {
				return err
			}
		}
		if first {
			buffer[offset] = byte(len(group))
			offset++
		}
		copy(buffer[offset:], group[i:end])
		offset += end - i
		payload += size
		i = end
	}
	finish()
	data, err := appendBudgetedSlice(p.data, buffer[:offset], budget, 1)
	if err != nil {
		return err
	}
	if p.markers > 0 {
		binary.BigEndian.PutUint16(data[len(p.data)-p.payload-3:], uint16(previousPayload+3))
	}
	p.markers, p.payload = markers, payload
	p.data = data
	return nil
}

// begin 开始处理一个瓦片分段，设置待处理的包头总长度
// 入参: length 包头总字节数, budget 编码内存预算
// 返回: error 错误信息
func (p *mainPacketHeaderEncoding) begin(length uint64, budget *layoutBudget) error {
	if p.remaining != 0 || p.first {
		return FormatError("incomplete PPM tile-part")
	}
	if length > math.MaxUint32 {
		return &LimitError{Resource: "PPM tile-part header bytes", Limit: math.MaxUint32, Required: length}
	}
	p.remaining, p.first = length, true
	if length == 0 {
		return p.append(nil, budget)
	}
	return nil
}

// append 写入完整包头，或核对包头与预编码结果是否一致
// 入参: header 包头及可选EPH, budget 编码内存预算
// 返回: error 错误信息
func (p *mainPacketHeaderEncoding) append(header []byte, budget *layoutBudget) error {
	if uint64(len(header)) > p.remaining || len(header) == 0 && (!p.first || p.remaining != 0) {
		return FormatError("PPM tile-part header length")
	}
	var prefix [4]byte
	count := 0
	if p.first {
		binary.BigEndian.PutUint32(prefix[:], uint32(p.remaining))
		count = 4
	}
	size := count + len(header)
	if size > packedHeaderPayload {
		return &LimitError{Resource: "PPM packet header bytes", Limit: uint64(packedHeaderPayload - count), Required: uint64(len(header))}
	}
	if !p.collect {
		position, payload := p.position, p.payload
		if payload == 0 {
			if len(p.data)-position < 9 {
				return FormatError("encoded PPM marker count")
			}
			payload = int(binary.BigEndian.Uint16(p.data[position+2:])) - 3
			position += 5
		}
		if size > payload || size > len(p.data)-position || !bytes.Equal(p.data[position:position+count], prefix[:count]) || !bytes.Equal(p.data[position+count:position+size], header) {
			return FormatError("packet headers changed between encoding passes")
		}
		p.position, p.payload = position+size, payload-size
		p.remaining -= uint64(len(header))
		p.first = false
		return nil
	}
	tail := p.remaining - uint64(len(header))
	start := p.markers == 0 || size > packedHeaderPayload-p.payload || tail < 4 && uint64(size)+tail > uint64(packedHeaderPayload-p.payload)
	extra := size
	if start {
		if p.markers != 0 && p.payload < 4 {
			return FormatError("PPM marker payload is too short")
		}
		if p.markers == 256 {
			return &LimitError{Resource: "encoded PPM markers", Limit: 256, Required: 257}
		}
		if uint64(size)+tail < 4 {
			return FormatError("PPM marker cannot contain a complete packet header")
		}
		extra += 5
	}
	data, err := growBudgeted(p.data, extra, budget, 1)
	if err != nil {
		return err
	}
	if start {
		data = append(data, 0xff, 0x60, 0, 0, byte(p.markers))
		p.markers++
		p.payload = 0
	}
	data = append(data, prefix[:count]...)
	data = append(data, header...)
	p.payload += size
	binary.BigEndian.PutUint16(data[len(data)-p.payload-3:], uint16(p.payload+3))
	p.data, p.remaining, p.first = data, tail, false
	return nil
}

// packMainHeaders 按瓦片分段收集PPM包头，输出时核对是否与预编码一致
// 入参: ctx 上下文, plan 编码参数, parts 分段索引, header 可复用包头缓冲, main PPM包头及读写状态
// 返回: error 错误信息
func (t *tileEncoding) packMainHeaders(ctx context.Context, plan encodingPlan, parts []encodedTilePart, header []byte, main *mainPacketHeaderEncoding) error {
	part, packets := 0, uint64(0)
	if err := main.begin(parts[0].headers, &t.budget); err != nil {
		return err
	}
	return t.walkPackets(ctx, plan, func(packet packetAddress) error {
		if packets == parts[part].packets {
			part++
			packets = 0
			if err := main.begin(parts[part].headers, &t.budget); err != nil {
				return err
			}
		}
		packets++
		writer := packetWriter{data: header[:0]}
		if err := t.packetHeader(&writer, packet.area, packet.layer); err != nil {
			return err
		}
		if plan.eph {
			writer.data = append(writer.data, 0xff, 0x92)
		}
		return main.append(writer.data, &t.budget)
	})
}
