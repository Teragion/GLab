// AO Lab: copied from https://github.com/carbonengine/CORTAO
//         commit ac41967b65080fe200e3a46bee3be9c7e0cb920a, src/CORTAOParameters.h
//         MIT license (Fenris Creations), see LICENSE.txt in this folder.
//         GLab changes (marked "// GLab:"):
//           - Left-handed view space (+X right, +Y up, +Z away from the camera) and row-vector, row-major matrices
//             (clip = view * M, m[row][col]), i.e. the Donut / D3DX convention. The same matrix elements are read as
//             upstream, but the projection and unprojection parameters are re-derived for w = +z.
//           - worldRadius -> CORTAOMainPassParameters.viewSpaceRadius (world-space radius, screen-space cap kept).
//           - #pragma once and inline functions (the header can be included from several translation units),
//             std::sqrt / std::log2 instead of std::sqrtf / std::log2f (not declared by every standard library),
//             CORTAOFilterPassParameters padded to 16 bytes to match the HLSL struct.
// CORTAO Carbon Engine Implementation v1.0.0
//
// © 2026 Fenris Creations. All rights reserved.

#pragma once // GLab

#include <cstdint>
#include <cmath>

namespace CORTAO
{

struct CORTAOConfigurationParameters
{
	uint32_t width;
	uint32_t height;
	uint32_t mipCount;
	uint32_t randomSeed;

	// GLab: true when texture coordinates grow downwards while NDC y grows upwards (D3D, and Donut on Vulkan).
	bool flipY;

	// GLab: row-vector, row-major, left-handed perspective projection (clip = view * projectionMatrix):
	//   row 0: ( projX,    0,        0, 0 )
	//   row 1: ( 0,        projY,    0, 0 )
	//   row 2: ( projOffX, projOffY, A, 1 )    projOff = off-center offset (+ TAA jitter), w = +z
	//   row 3: ( 0,        0,        B, 0 )
	// Only [0][0], [1][1], [2][0], [2][1] are read; of the inverse only [0][0], [1][1], [3][0], [3][1]
	// ( 1/projX, 1/projY, -projOffX/projX, -projOffY/projY ). A Donut float4x4 can be copied in directly.
	float projectionMatrix[4][4];
	float inverseProjectionMatrix[4][4];

	// Planes where the hardware depth is 0 and 1. far < near means reverse depth; either may be +INF.
	// Reverse-Z with an infinite far plane (Donut): nearPlane = +INF, farPlane = zNear.
	float nearPlane;
	float farPlane;

	float maxScreenspaceRadiusHeightRatio = 0.2f;
	float mipBias = -4.0f;
	float maxSlopeCompensation = 4.0f;
	float backfaceThreshold = 0.5f;
	float backfaceBoost = 0.5f;

	// GLab: world-space AO radius, capped by maxScreenspaceRadiusHeightRatio. <= 0: screen-space radius only.
	float worldRadius = 0.0f;

	//Filter parameters
	float filterDepthSensitivity = 512.0f;
	float filterNormalSensitivity = 16.0f;
};

struct CORTAOPrepassParameters
{
	uint32_t packedResolution;
	float depthScale;
	float depthOffset;
	uint32_t randomSeed;

	uint32_t mipCount;
	uint32_t _padding0;
	uint32_t _padding1;
	uint32_t _padding2;
};

inline void PopulatePrepassParameters( const CORTAOConfigurationParameters& configuration, CORTAOPrepassParameters* parameters )
{

	parameters->packedResolution = configuration.width | ( configuration.height << 16u );

	float nearPlane = configuration.nearPlane;
	float farPlane = configuration.farPlane;
	if( std::isinf( nearPlane ) )
	{
		//infinite nearPlane plane (reverse depth)
		parameters->depthScale = 1.0f / farPlane;
		parameters->depthOffset = 0.0f;
	}
	else if( std::isinf( farPlane ) )
	{
		//infinite farPlane plane
		parameters->depthScale = -1.0f / nearPlane;
		parameters->depthOffset = 1.0f / nearPlane;
	}
	else
	{
		//standard case with finite nearPlane and farPlane planes (reverse depth is supported).
		parameters->depthScale = ( nearPlane - farPlane ) / ( nearPlane * farPlane );
		parameters->depthOffset = 1.0f / nearPlane;
	}

	parameters->randomSeed = configuration.randomSeed;
	parameters->mipCount = configuration.mipCount;
}

struct CORTAOMainPassParameters
{

	uint32_t packedResolution;
	uint32_t randomSeed;
	float normalBias;
	float maxApparentCircleRadiusCoefficient;

	float unprojectParamsX;
	float unprojectParamsY;
	float unprojectParamsZ;
	float unprojectParamsW;

	float projectionParamsX;
	float projectionParamsY;
	float projectionParamsZ;
	float projectionParamsW;

	float mipBias;
	float inverseMaxSlopeCompensation;
	float backfaceThreshold;
	float backfaceBoost;

	// GLab: world-space radius (see CORTAOMainPass.h).
	float viewSpaceRadius;
	// GLab: bent normal weighting, CORTAO_BENT_NORMAL_* in CORTAOMainPass.h (0 = original). Set by the application.
	uint32_t bentNormalMode;
	uint32_t _padding1;
	uint32_t _padding2;
};

inline void PopulateMainPassParameters( const CORTAOConfigurationParameters& configuration, CORTAOMainPassParameters* parameters )
{

	float projX = configuration.projectionMatrix[0][0];
	float projY = configuration.projectionMatrix[1][1];
	float projOffsetX = configuration.projectionMatrix[2][0];
	float projOffsetY = configuration.projectionMatrix[2][1];

	float invX = configuration.inverseProjectionMatrix[0][0];
	float invY = configuration.inverseProjectionMatrix[1][1];
	float invOffsetX = configuration.inverseProjectionMatrix[3][0];
	float invOffsetY = configuration.inverseProjectionMatrix[3][1];

	parameters->packedResolution = configuration.width | ( configuration.height << 16u );
	parameters->randomSeed = configuration.randomSeed;
	parameters->normalBias = invX / (float)configuration.width * std::sqrt( 2.0f );

	// GLab: re-derived for a left-handed view space (w = +z). With uv in [0, 1] and ndc = clip.xy / z:
	//   ndc.x = projX * x/z + projOffX,  u = 0.5 * ndc.x + 0.5
	//   ndc.y = projY * y/z + projOffY,  v = 0.5 - 0.5 * ndc.y (flipY) or 0.5 + 0.5 * ndc.y
	// Unprojection (shader: p = ( uv * U.xy + U.zw, 1 ) * linearDepth):
	//   x/z = ( ndc.x - projOffX ) / projX = 2 invX u - invX + invOffX
	// Projection (shader: uv = ( pX x + pZ z, pY y + pW z ) / z):
	//   u = ( 0.5 projX x + ( 0.5 + 0.5 projOffX ) z ) / z
	if( configuration.flipY )
	{
		parameters->unprojectParamsX = +2.0f * invX;
		parameters->unprojectParamsY = -2.0f * invY;
		parameters->unprojectParamsZ = -invX + invOffsetX;
		parameters->unprojectParamsW = +invY + invOffsetY;

		parameters->projectionParamsX = +0.5f * projX;
		parameters->projectionParamsY = -0.5f * projY;
		parameters->projectionParamsZ = 0.5f + 0.5f * projOffsetX;
		parameters->projectionParamsW = 0.5f - 0.5f * projOffsetY;
	}
	else
	{
		parameters->unprojectParamsX = +2.0f * invX;
		parameters->unprojectParamsY = +2.0f * invY;
		parameters->unprojectParamsZ = -invX + invOffsetX;
		parameters->unprojectParamsW = -invY + invOffsetY;

		parameters->projectionParamsX = +0.5f * projX;
		parameters->projectionParamsY = +0.5f * projY;
		parameters->projectionParamsZ = 0.5f + 0.5f * projOffsetX;
		parameters->projectionParamsW = 0.5f + 0.5f * projOffsetY;
	}

	float maxApparentCircleRadius = invY * configuration.maxScreenspaceRadiusHeightRatio * 2.0f;
	parameters->maxApparentCircleRadiusCoefficient = maxApparentCircleRadius / std::sqrt( maxApparentCircleRadius * maxApparentCircleRadius + 1.0f );
	parameters->mipBias = std::log2( projY * (float)configuration.height * 0.5f ) + configuration.mipBias;
	parameters->inverseMaxSlopeCompensation = 1.0f / configuration.maxSlopeCompensation;
	parameters->backfaceThreshold = configuration.backfaceThreshold;

	parameters->backfaceBoost = configuration.backfaceBoost;

	parameters->viewSpaceRadius = configuration.worldRadius; // GLab
	parameters->bentNormalMode = 0; // GLab: original; the application overrides it
	parameters->_padding1 = 0;
	parameters->_padding2 = 0;
}


struct CORTAOFilterPassParameters
{
	uint32_t packedResolution;
	float depthSensitivity;
	float normalSensitivity;
	uint32_t _padding0; // GLab: matches the HLSL struct (16 bytes)
};

inline void PopulateFilterPassParameters( const CORTAOConfigurationParameters& configuration, CORTAOFilterPassParameters* parameters )
{
	parameters->packedResolution = configuration.width | ( configuration.height << 16u );
	parameters->depthSensitivity = configuration.filterDepthSensitivity;
	parameters->normalSensitivity = configuration.filterNormalSensitivity;
	parameters->_padding0 = 0;
}
}
