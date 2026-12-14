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

//go:build !amd64 && !arm64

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

// simdLift53FwdPredictRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53FwdPredictRowI32(dst, a, b []int32) {
	lift53FwdPredictRowGeneric(dst, a, b)
}

// simdLift53FwdUpdateRowI32 在非SIMD平台回退至纯Go实现
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateRowI32(dst, a, b []int32) {
	lift53FwdUpdateRowGeneric(dst, a, b)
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
