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

//go:build (!amd64 && !arm64) || purego

package j2kgo

// simdLift53InvPredictRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53InvPredictRowI32(dst, a, b []int32) {
	lift53InvPredictRowGeneric(dst, a, b)
}

// simdLift53InvUpdateRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53InvUpdateRowI32(dst, a, b []int32) {
	lift53InvUpdateRowGeneric(dst, a, b)
}

// simdLift53FwdUpdateRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateRowI32(dst, a, b []int32) {
	lift53FwdUpdateRowGeneric(dst, a, b)
}

// simdLift53InvPredictOutRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53InvPredictOutRowI32(dst, src, a, b []int32) {
	lift53InvPredictOutRowGeneric(dst, src, a, b)
}

// simdLift53InvUpdateOutRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53InvUpdateOutRowI32(dst, src, a, b []int32) {
	lift53InvUpdateOutRowGeneric(dst, src, a, b)
}

// simdLift53FwdPredictOutRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53FwdPredictOutRowI32(dst, src, a, b []int32) {
	lift53FwdPredictOutRowGeneric(dst, src, a, b)
}

// simdLift53FwdUpdateOutRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateOutRowI32(dst, src, a, b []int32) {
	lift53FwdUpdateOutRowGeneric(dst, src, a, b)
}

// simdLift53InvUpdateInterleaveI32 在非SIMD平台回退至纯Go实现
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, hiFirst 高频是否位于偶位
func simdLift53InvUpdateInterleaveI32(dst, hi, loA, loB []int32, hiFirst bool) {
	lift53InvUpdateInterleaveGeneric(dst, hi, loA, loB, hiFirst)
}

// simdDeinterleaveI32 在非SIMD平台回退至纯Go实现
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入
func simdDeinterleaveI32(evenDst, oddDst, src []int32) {
	deinterleaveI32Generic(evenDst, oddDst, src)
}

// simdScaleCopyRowF32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标行, src 源行, factor 缩放系数
func simdScaleCopyRowF32(dst, src []float32, factor float32) {
	scaleCopyRowF32Generic(dst, src, factor)
}

// simdLift97RowF32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97RowF32(dst, a, b []float32, factor float32) {
	lift97RowF32Generic(dst, a, b, factor)
}

// simdLift97OutRowF32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97OutRowF32(dst, src, a, b []float32, factor float32) {
	lift97OutRowF32Generic(dst, src, a, b, factor)
}

// simdLift97InterleaveF32 在非SIMD平台回退至纯Go实现
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, factor 提升系数, hiFirst 高频是否位于偶位
func simdLift97InterleaveF32(dst, hi, loA, loB []float32, factor float32, hiFirst bool) {
	lift97InterleaveF32Generic(dst, hi, loA, loB, factor, hiFirst)
}

// simdDeinterleaveScaleF32 在非SIMD平台回退至纯Go实现
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入, evenScale 偶位系数, oddScale 奇位系数
func simdDeinterleaveScaleF32(evenDst, oddDst, src []float32, evenScale, oddScale float32) {
	deinterleaveScaleF32Generic(evenDst, oddDst, src, evenScale, oddScale)
}

// simdScaleCopyRowF64 在非SIMD平台回退至纯Go实现
// 入参: dst 目标行, src 源行, factor 缩放系数
func simdScaleCopyRowF64(dst, src []float64, factor float64) {
	scaleCopyRowF64Generic(dst, src, factor)
}

// simdLift97RowF64 在非SIMD平台回退至纯Go实现
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97RowF64(dst, a, b []float64, factor float64) {
	lift97RowF64Generic(dst, a, b, factor)
}

// simdLift97OutRowF64 在非SIMD平台回退至纯Go实现
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97OutRowF64(dst, src, a, b []float64, factor float64) {
	lift97OutRowF64Generic(dst, src, a, b, factor)
}

// simdLift97InterleaveF64 在非SIMD平台回退至纯Go实现
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, factor 提升系数, hiFirst 高频是否位于偶位
func simdLift97InterleaveF64(dst, hi, loA, loB []float64, factor float64, hiFirst bool) {
	lift97InterleaveF64Generic(dst, hi, loA, loB, factor, hiFirst)
}

// simdDeinterleaveScaleF64 在非SIMD平台回退至纯Go实现
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入, evenScale 偶位系数, oddScale 奇位系数
func simdDeinterleaveScaleF64(evenDst, oddDst, src []float64, evenScale, oddScale float64) {
	deinterleaveScaleF64Generic(evenDst, oddDst, src, evenScale, oddScale)
}

// simdDeinterleaveF64 在非SIMD平台回退至纯Go实现
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入
func simdDeinterleaveF64(evenDst, oddDst, src []float64) {
	deinterleaveF64Generic(evenDst, oddDst, src)
}

// simdRCTInverseI32 在非SIMD平台回退至纯Go实现
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdRCTInverseI32(y, cb, cr []int32) {
	rctInverseI32Generic(y, cb, cr)
}

// simdRCTForwardI32 在非SIMD平台回退至纯Go实现
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdRCTForwardI32(r, g, b []int32) {
	rctForwardI32Generic(r, g, b)
}

// simdStoreComponentI32ToU8 在非SIMD平台回退至纯Go实现
// 入参: dst 目标字节行, src 源int32行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func simdStoreComponentI32ToU8(dst []byte, src []int32, lo, hi, off int32) {
	storeComponentI32ToU8Generic(dst, src, lo, hi, off)
}

// simdStoreComponentI32ToU16 在非SIMD平台回退至纯Go实现
// 入参: dst 目标字节行, src 源int32行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func simdStoreComponentI32ToU16(dst []byte, src []int32, lo, hi, off int32) {
	storeComponentI32ToU16Generic(dst, src, lo, hi, off)
}

// simdStoreComponentF32ToU8 在非SIMD平台回退至纯Go实现
// 入参: dst 目标字节行, src 源float32行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func simdStoreComponentF32ToU8(dst []byte, src []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	storeComponentF32ToU8Generic(dst, src, fLo, fHi, fOff, fBias, bias32)
}

// simdStoreComponentF32ToU16 在非SIMD平台回退至纯Go实现
// 入参: dst 目标字节行, src 源float32行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func simdStoreComponentF32ToU16(dst []byte, src []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	storeComponentF32ToU16Generic(dst, src, fLo, fHi, fOff, fBias, bias32)
}

// simdICTInverseF32 在非SIMD平台回退至纯Go实现
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdICTInverseF32(y, cb, cr []float32) {
	ictInverseF32Generic(y, cb, cr)
}

// simdSYCC444ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y Y分量行, cb Cb分量行, cr Cr分量行
func simdSYCC444ToRGBAOpaque(dst, y, cb, cr []byte) {
	sycc444ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdSYCC420ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y 长度为2*m的Y分量行, cb 长度为m的Cb分量行, cr 长度为m的Cr分量行
func simdSYCC420ToRGBAOpaque(dst, y, cb, cr []byte) {
	sycc420ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdSYCC444ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y Y分量行, cb Cb分量行, cr Cr分量行, alpha Alpha分量行
func simdSYCC444ToRGBA(dst, y, cb, cr, alpha []byte) {
	sycc444ToRGBAGeneric(dst, y, cb, cr, alpha)
}

// simdSYCC420ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y 长度为2*m的Y分量行, cb 长度为m的Cb分量行, cr 长度为m的Cr分量行, alpha 长度为2*m的Alpha分量行
func simdSYCC420ToRGBA(dst, y, cb, cr, alpha []byte) {
	sycc420ToRGBAGeneric(dst, y, cb, cr, alpha)
}

// simdSYCCRGBAInPlace 在非SIMD平台回退至纯Go实现
// 入参: pix 4字节像素行切片
func simdSYCCRGBAInPlace(pix []byte) {
	syccRGBAInPlaceGeneric(pix)
}

// simdPackRGBI32ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本
func simdPackRGBI32ToRGBAOpaque(dst []byte, r, g, b []int32) {
	packRGBI32ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBF32ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本
func simdPackRGBF32ToRGBAOpaque(dst []byte, r, g, b []float32) {
	packRGBF32ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBAI32ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本, a 透明通道样本
func simdPackRGBAI32ToRGBA(dst []byte, r, g, b, a []int32) {
	packRGBAI32ToRGBAGeneric(dst, r, g, b, a)
}

// simdPackRGBAF32ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本, a 透明通道样本
func simdPackRGBAF32ToRGBA(dst []byte, r, g, b, a []float32) {
	packRGBAF32ToRGBAGeneric(dst, r, g, b, a)
}

// simdRCTPackI32ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本
func simdRCTPackI32ToRGBAOpaque(dst []byte, y, cb, cr []int32) {
	rctPackI32ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdRCTPackI32ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本, a 透明通道样本
func simdRCTPackI32ToRGBA(dst []byte, y, cb, cr, a []int32) {
	rctPackI32ToRGBAGeneric(dst, y, cb, cr, a)
}

// simdICTPackF32ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本
func simdICTPackF32ToRGBAOpaque(dst []byte, y, cb, cr []float32) {
	ictPackF32ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdICTPackF32ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本, a 透明通道样本
func simdICTPackF32ToRGBA(dst []byte, y, cb, cr, a []float32) {
	ictPackF32ToRGBAGeneric(dst, y, cb, cr, a)
}

// simdRCTStoreU8 在非SIMD平台回退至纯Go实现
// 入参: dst0 R目标行, dst1 G目标行, dst2 B目标行, y 亮度源行, cb 蓝差源行, cr 红差源行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func simdRCTStoreU8(dst0, dst1, dst2 []byte, y, cb, cr []int32, lo, hi, off int32) {
	rctStoreU8Generic(dst0, dst1, dst2, y, cb, cr, lo, hi, off)
}

// simdICTStoreU8 在非SIMD平台回退至纯Go实现
// 入参: dst0 R目标行, dst1 G目标行, dst2 B目标行, y 亮度源行, cb 蓝差源行, cr 红差源行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func simdICTStoreU8(dst0, dst1, dst2 []byte, y, cb, cr []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	ictStoreU8Generic(dst0, dst1, dst2, y, cb, cr, fLo, fHi, fOff, fBias, bias32)
}

// simdPackRGBU8ToRGBAOpaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行
func simdPackRGBU8ToRGBAOpaque(dst, r, g, b []byte) {
	packRGBU8ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBAU8ToRGBA 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行, a 透明通道行
func simdPackRGBAU8ToRGBA(dst, r, g, b, a []byte) {
	packRGBAU8ToRGBAGeneric(dst, r, g, b, a)
}

// simdDeinterleaveRGBA8 在非SIMD平台回退至纯Go实现
// 入参: rDst 红通道目标行, gDst 绿通道目标行, bDst 蓝通道目标行, aDst 透明通道目标行, src 交错RGBA源行
func simdDeinterleaveRGBA8(rDst, gDst, bDst, aDst, src []byte) {
	deinterleaveRGBA8Generic(rDst, gDst, bDst, aDst, src)
}

// simdICTInverseF64 在非SIMD平台回退至纯Go实现
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdICTInverseF64(y, cb, cr []float64) {
	ictInverseF64Generic(y, cb, cr)
}

// simdICTForwardF64 在非SIMD平台回退至纯Go实现
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdICTForwardF64(r, g, b []float64) {
	ictForwardF64Generic(r, g, b)
}

// simdRCTInverseI64 在非SIMD平台回退至纯Go实现
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
// 返回: bool 输入是否全部在合法算术范围内
func simdRCTInverseI64(y, cb, cr []int64) bool {
	return rctInverseI64Generic(y, cb, cr)
}

// simdRCTForwardI64 在非SIMD平台回退至纯Go实现
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
// 返回: bool 输入是否全部在合法算术范围内
func simdRCTForwardI64(r, g, b []int64) bool {
	return rctForwardI64Generic(r, g, b)
}

// simdDequantStripeF32U32Col 在非SIMD平台回退至纯Go实现
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, commonHalf 统一中点偏移, scale 量化步长
func simdDequantStripeF32U32Col(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float32, commonHalf, scale float64) {
	dequantStripeF32U32ColGeneric(cols, mag32, dst0, dst1, dst2, dst3, commonHalf, scale)
}

// simdStoreStripeI32U32Col 在非SIMD平台回退至纯Go实现
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, midBit 统一中点位掩码
func simdStoreStripeI32U32Col(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []int32, midBit uint32) {
	storeStripeI32U32ColGeneric(cols, mag32, dst0, dst1, dst2, dst3, midBit)
}

// simdDequantStripeF64U32Col 在非SIMD平台回退至纯Go实现
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, commonHalf 统一中点偏移, scale 量化步长
func simdDequantStripeF64U32Col(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float64, commonHalf, scale float64) {
	dequantStripeF64U32ColGeneric(cols, mag32, dst0, dst1, dst2, dst3, commonHalf, scale)
}

// simdDequantStripeF32U32ColSPP 在非SIMD平台回退至纯Go实现
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visHalf 末遍已访问中点偏移, unvisHalf 末遍未访问中点偏移, scale 量化步长
func simdDequantStripeF32U32ColSPP(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float32, visHalf, unvisHalf, scale float64) {
	dequantStripeF32U32ColSPPGeneric(cols, mag32, dst0, dst1, dst2, dst3, visHalf, unvisHalf, scale)
}

// simdStoreStripeI32U32ColSPP 在非SIMD平台回退至纯Go实现
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visMid 末遍已访问中点位掩码, unvisMid 末遍未访问中点位掩码
func simdStoreStripeI32U32ColSPP(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []int32, visMid, unvisMid uint32) {
	storeStripeI32U32ColSPPGeneric(cols, mag32, dst0, dst1, dst2, dst3, visMid, unvisMid)
}

// simdDequantStripeF64U32ColSPP 在非SIMD平台回退至纯Go实现
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visHalf 末遍已访问中点偏移, unvisHalf 末遍未访问中点偏移, scale 量化步长
func simdDequantStripeF64U32ColSPP(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float64, visHalf, unvisHalf, scale float64) {
	dequantStripeF64U32ColSPPGeneric(cols, mag32, dst0, dst1, dst2, dst3, visHalf, unvisHalf, scale)
}

// simdWaveletRows53InverseInterleaved4I32 在非SIMD平台回退至纯Go实现
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点
func simdWaveletRows53InverseInterleaved4I32(data []int32, stride, w, originX int) {
	waveletRows53InverseInterleaved4Generic(data, stride, w, originX)
}

// simdWaveletRows53Inverse4I32 在非SIMD平台回退至纯Go实现
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, loBuf 长度不小于4*lowCount的低频临时缓冲
func simdWaveletRows53Inverse4I32(data []int32, stride, w, originX int, loBuf []int32) {
	waveletRows53Inverse4Generic(data, stride, w, originX, loBuf)
}

// simdWaveletRows53Forward4I32 在非SIMD平台回退至纯Go实现
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, hiBuf 长度不小于4*highCount的高频临时缓冲
func simdWaveletRows53Forward4I32(data []int32, stride, w, originX int, hiBuf []int32) {
	waveletRows53Forward4Generic(data, stride, w, originX, hiBuf)
}

// simdWaveletRow97InverseF64 在非SIMD平台返回false交由标量路径执行
// 入参: row 分区行切片, scratch 临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97InverseF64(row, scratch []float64, originX int) bool {
	return false
}

// simdWaveletRow97ForwardF64 在非SIMD平台返回false交由标量路径执行
// 入参: row 交错行切片, scratch 临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97ForwardF64(row, scratch []float64, originX int) bool {
	return false
}

// simdWaveletRow97InverseF32 在非SIMD平台返回false交由标量路径执行
// 入参: row 分区行切片, scratch 临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97InverseF32(row, scratch []float32, originX int) bool {
	return false
}

// simdLift97ColInvStepF64 在非SIMD平台回退至纯Go实现
// 入参: outEven 偶输出行, outOdd 奇输出行, loSrc 未缩放低频源行, hiSrc 未缩放高频源行, state 4行状态缓冲
func simdLift97ColInvStepF64(outEven, outOdd, loSrc, hiSrc []float64, state *[4 * 64]float64) {
	lift97ColInvStepF64Generic(outEven, outOdd, loSrc, hiSrc, state)
}

// simdLift97ColFwdStepF64 在非SIMD平台回退至纯Go实现
// 入参: outLo 低频输出行, outHi 高频输出行, oSrc 奇源行, eSrc 偶源行, state 4行状态缓冲
func simdLift97ColFwdStepF64(outLo, outHi, oSrc, eSrc []float64, state *[4 * 64]float64) {
	lift97ColFwdStepF64Generic(outLo, outHi, oSrc, eSrc, state)
}

// simdLift97ColInvStepF32 在非SIMD平台回退至纯Go实现
// 入参: outEven 偶输出行, outOdd 奇输出行, loSrc 未缩放低频源行, hiSrc 未缩放高频源行, state 4行状态缓冲
func simdLift97ColInvStepF32(outEven, outOdd, loSrc, hiSrc []float32, state *[4 * 64]float32) {
	lift97ColInvStepF32Generic(outEven, outOdd, loSrc, hiSrc, state)
}

// simdLift97ColInvChunkF32 在非SIMD平台回退至纯Go步进实现
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 低频半缓冲, state 4行状态缓冲, dstOff 起始输出行, hiOff 起始高频行, cols 列数, steps 总步数
func simdLift97ColInvChunkF32(data []float32, stride int, block []float32, state *[4 * 64]float32, dstOff, hiOff, cols, steps int) {
	for t := range steps {
		dRow := dstOff + t*2
		lift97ColInvStepF32Generic(
			data[dRow*stride:dRow*stride+cols],
			data[(dRow+1)*stride:(dRow+1)*stride+cols],
			block[(2+t)*cols:(3+t)*cols],
			data[(hiOff+t)*stride:(hiOff+t)*stride+cols],
			state,
		)
	}
}

// simdLift97ColInvChunkF64 在非SIMD平台回退至纯Go步进实现
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 低频半缓冲, state 4行状态缓冲, dstOff 起始输出行, hiOff 起始高频行, cols 列数, steps 总步数
func simdLift97ColInvChunkF64(data []float64, stride int, block []float64, state *[4 * 64]float64, dstOff, hiOff, cols, steps int) {
	for t := range steps {
		dRow := dstOff + t*2
		lift97ColInvStepF64Generic(
			data[dRow*stride:dRow*stride+cols],
			data[(dRow+1)*stride:(dRow+1)*stride+cols],
			block[(2+t)*cols:(3+t)*cols],
			data[(hiOff+t)*stride:(hiOff+t)*stride+cols],
			state,
		)
	}
}

// simdLift97ColFwdChunkF64 在非SIMD平台回退至纯Go步进实现
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 高频半缓冲, state 4行状态缓冲, srcOff 起始源行, dstLoOff 起始低频输出行, dstHiOff 起始高频输出行, cols 列数, steps 总步数
func simdLift97ColFwdChunkF64(data []float64, stride int, block []float64, state *[4 * 64]float64, srcOff, dstLoOff, dstHiOff, cols, steps int) {
	for t := range steps {
		sRow := srcOff + t*2
		lift97ColFwdStepF64Generic(
			data[(dstLoOff+t)*stride:(dstLoOff+t)*stride+cols],
			block[(dstHiOff+t)*cols:(dstHiOff+t+1)*cols],
			data[sRow*stride:sRow*stride+cols],
			data[(sRow+1)*stride:(sRow+1)*stride+cols],
			state,
		)
	}
}

// simdBswapU16 在非SIMD平台回退至纯Go实现
// 入参: dst 大端输出行, src 小端输入行
func simdBswapU16(dst, src []byte) {
	bswapU16Generic(dst, src)
}

// simdPackRGBU16ToRGBA64Opaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行
func simdPackRGBU16ToRGBA64Opaque(dst, r, g, b []byte) {
	packRGBU16ToRGBA64OpaqueGeneric(dst, r, g, b)
}

// simdPackRGBAU16ToRGBA64 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行, a 透明通道小端行
func simdPackRGBAU16ToRGBA64(dst, r, g, b, a []byte) {
	packRGBAU16ToRGBA64Generic(dst, r, g, b, a)
}

// simdScale12ToU16BE 在非SIMD平台回退至纯Go实现
// 入参: dst 大端16位输出行, src 小端12位输入行
func simdScale12ToU16BE(dst, src []byte) {
	scale12ToU16BEGeneric(dst, src)
}

// simdPackRGB12ToRGBA64Opaque 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行
func simdPackRGB12ToRGBA64Opaque(dst, r, g, b []byte) {
	packRGB12ToRGBA64OpaqueGeneric(dst, r, g, b)
}

// simdPackRGBA12ToRGBA64 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行, a 透明通道小端行
func simdPackRGBA12ToRGBA64(dst, r, g, b, a []byte) {
	packRGBA12ToRGBA64Generic(dst, r, g, b, a)
}

// simdICCMatrix3x3F64 在非SIMD平台回退至纯Go实现
// 入参: dstR R输出, dstG G输出, dstB B输出, srcR R输入, srcG G输入, srcB B输入, mat 行优先3x3矩阵
func simdICCMatrix3x3F64(dstR, dstG, dstB, srcR, srcG, srcB []float64, mat *[9]float64) {
	iccMatrix3x3F64Generic(dstR, dstG, dstB, srcR, srcG, srcB, mat)
}

// simdICTForwardF32 在非SIMD平台回退至纯Go实现
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdICTForwardF32(r, g, b []float32) {
	ictForwardF32Generic(r, g, b)
}

// simdWaveletRow97ForwardF32 在非SIMD平台直接返回false以走纯Go路径
// 入参: row 交错行切片, scratch 临时缓冲, originX 横轴起点
// 返回: bool 恒为false
func simdWaveletRow97ForwardF32(row, scratch []float32, originX int) bool {
	return false
}

// simdLift97ColFwdChunkF32 在非SIMD平台回退至纯Go步进实现
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 高频半缓冲, state 4行状态缓冲, srcOff 起始源行, dstLoOff 起始低频输出行, dstHiOff 起始高频输出行, cols 列数, steps 总步数
func simdLift97ColFwdChunkF32(data []float32, stride int, block []float32, state *[4 * 64]float32, srcOff, dstLoOff, dstHiOff, cols, steps int) {
	for t := range steps {
		sRow := srcOff + t*2
		lift97ColFwdStepF32Generic(
			data[(dstLoOff+t)*stride:(dstLoOff+t)*stride+cols],
			block[(dstHiOff+t)*cols:(dstHiOff+t+1)*cols],
			data[sRow*stride:sRow*stride+cols],
			data[(sRow+1)*stride:(sRow+1)*stride+cols],
			state,
		)
	}
}

// simdLoadEncodeStripeI32 在非SIMD平台回退至纯Go实现
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, limit32 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func simdLoadEncodeStripeI32(r0, r1, r2, r3 []int32, sCols, mStripe []uint32, limit32 int32, needRates bool) (uint32, float64, bool, bool) {
	return loadEncodeStripeI32Generic(r0, r1, r2, r3, sCols, mStripe, limit32, needRates)
}

// simdLoadEncodeStripeF32 在非SIMD平台回退至纯Go实现
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, invScale 量化步长倒数, limitF 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func simdLoadEncodeStripeF32(r0, r1, r2, r3 []float32, sCols, mStripe []uint32, invScale, limitF float32, needRates bool) (uint32, float64, bool, bool) {
	return loadEncodeStripeF32Generic(r0, r1, r2, r3, sCols, mStripe, invScale, limitF, needRates)
}

// simdLoadEncodeStripeF64 在非SIMD平台回退至纯Go实现
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, scale 量化步长, limitF 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func simdLoadEncodeStripeF64(r0, r1, r2, r3 []float64, sCols, mStripe []uint32, scale, limitF float64, needRates bool) (uint32, float64, bool, bool) {
	return loadEncodeStripeF64Generic(r0, r1, r2, r3, sCols, mStripe, scale, limitF, needRates)
}

// simdQuantizeSRGBChunk255 在非SIMD平台回退至纯Go实现
// 入参: dst 目标RGBA行字节, r R线性强度块, g G线性强度块, b B线性强度块
func simdQuantizeSRGBChunk255(dst []byte, r, g, b []float64) {
	quantizeSRGBChunk255Generic(dst, r, g, b)
}

// simdLift97ColInvChunkF32Rolling 在非SIMD平台回退至纯Go步进实现
// 入参: out 连续L1输出块, outStride 输出行跨度, loBase 低频波次输入起点, hiBase 高频波次输入起点, waveStride 波次输入行跨度, state 4行状态缓冲, cols 列数, steps 总步数
func simdLift97ColInvChunkF32Rolling(out []float32, outStride int, loBase, hiBase []float32, waveStride int, state *[4 * 64]float32, cols, steps int) {
	for t := range steps {
		r := t * 2
		lift97ColInvStepF32Generic(
			out[r*outStride:r*outStride+cols],
			out[(r+1)*outStride:(r+1)*outStride+cols],
			loBase[t*waveStride:t*waveStride+cols],
			hiBase[t*waveStride:t*waveStride+cols],
			state,
		)
	}
}
