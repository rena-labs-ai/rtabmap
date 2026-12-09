/*
Copyright (c) 2025 Felix Toft
Copyright (c) 2010-2016, Mathieu Labbe - IntRoLab - Universite de Sherbrooke
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the Universite de Sherbrooke nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifndef CUVSLAMCOVARIANCE_H_
#define CUVSLAMCOVARIANCE_H_

#include "rtabmap/core/Transform.h"
#include "rtabmap/utilite/ULogger.h"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>

namespace rtabmap {

inline constexpr double kCuVSLAMLinearVarianceScale = 150.0;
inline constexpr double kCuVSLAMAngularVarianceScale = 1500.0;
inline constexpr double kCuVSLAMMinLinearVariance = 2e-4;
inline constexpr double kCuVSLAMMinAngularVariance = 5e-4;

inline cv::Mat cuvslamHighCovariance()
{
	return cv::Mat::eye(6, 6, CV_64FC1) * 9999.0;
}

inline cv::Mat cuvslamDefaultInitialCovariance()
{
	cv::Mat cov = cv::Mat::zeros(6, 6, CV_64FC1);
	for(int i = 0; i < 3; ++i)
	{
		cov.at<double>(i, i) = kCuVSLAMMinLinearVariance;
		cov.at<double>(i + 3, i + 3) = kCuVSLAMMinAngularVariance;
	}
	return cov;
}

// Converts cuVSLAM's 6x6 row-major world_from_rig covariance (world translation
// and fixed-axis world rotation in radians) into the incremental step covariance
// in previousPose's body frame, scaled to 1 Hz SLAM keyframe drift.
inline cv::Mat cuvslamRelativeCovariance(
    const Transform & previousPose,
    const float * absoluteCovariance,
    cv::Mat * lastValidCovariance = nullptr)
{
	using Matrix6d = Eigen::Matrix<double, 6, 6>;

	Matrix6d covariance;
	for(int row = 0; row < 6; ++row)
	{
		for(int column = 0; column < 6; ++column)
		{
			covariance(row, column) = absoluteCovariance[row * 6 + column];
		}
	}
	if(!covariance.allFinite())
	{
		UWARN("cuVSLAM returned a non-finite covariance");
		return cuvslamHighCovariance();
	}
	for(int i = 0; i < 6; ++i)
	{
		if(covariance(i, i) < 0.0)
		{
			UWARN("cuVSLAM returned a negative covariance diagonal");
			return cuvslamHighCovariance();
		}
	}
	covariance = 0.5 * (covariance + covariance.transpose());

	Eigen::SelfAdjointEigenSolver<Matrix6d> solver(covariance);
	if(solver.info() != Eigen::Success)
	{
		UWARN("Could not validate the cuVSLAM covariance");
		return cuvslamHighCovariance();
	}
	const double maxAbsEigenvalue = solver.eigenvalues().cwiseAbs().maxCoeff();
	const double tolerance = std::max(1e-12, 1e-6 * maxAbsEigenvalue);
	if(solver.eigenvalues().minCoeff() < -tolerance)
	{
		UWARN("cuVSLAM returned an indefinite covariance");
		return cuvslamHighCovariance();
	}

	// On the initial frame (all zeros) and on zero-motion frames where cuVSLAM
	// skips local bundle adjustment, cuVSLAM emits an unconditioned unit angular
	// prior (~1.0 rad^2) whose world translation diagonal grows as 1 + ||t||^2.
	constexpr double kUnconditionedAngularVarianceThreshold = 0.1;
	if(maxAbsEigenvalue == 0.0 ||
	   covariance.diagonal().tail<3>().maxCoeff() >= kUnconditionedAngularVarianceThreshold)
	{
		if(lastValidCovariance && !lastValidCovariance->empty())
		{
			return lastValidCovariance->clone();
		}
		return cuvslamDefaultInitialCovariance();
	}

	const Eigen::Matrix<double, 6, 1> eigenvalues = solver.eigenvalues().cwiseMax(1e-9);
	const Matrix6d conditioned =
	    solver.eigenvectors() * eigenvalues.asDiagonal() * solver.eigenvectors().transpose();

	Eigen::Matrix3d prevToWorld;
	prevToWorld << previousPose.r11(), previousPose.r12(), previousPose.r13(),
	               previousPose.r21(), previousPose.r22(), previousPose.r23(),
	               previousPose.r31(), previousPose.r32(), previousPose.r33();
	const Eigen::Matrix3d worldToPrev = prevToWorld.transpose();

	Matrix6d propagated;
	propagated.topLeftCorner<3, 3>() = worldToPrev * conditioned.topLeftCorner<3, 3>() * prevToWorld;
	propagated.topRightCorner<3, 3>() = worldToPrev * conditioned.topRightCorner<3, 3>() * prevToWorld;
	propagated.bottomLeftCorner<3, 3>() = propagated.topRightCorner<3, 3>().transpose();
	propagated.bottomRightCorner<3, 3>() = worldToPrev * conditioned.bottomRightCorner<3, 3>() * prevToWorld;

	// cuVSLAM's single-frame bundle-adjustment variance (~1e-6) makes odometry links ~1000x
	// stiffer than visual loop closures, so scale it to 1 Hz keyframe drift.
	Eigen::Matrix<double, 6, 1> scaleDiag;
	scaleDiag.head<3>().setConstant(std::sqrt(kCuVSLAMLinearVarianceScale));
	scaleDiag.tail<3>().setConstant(std::sqrt(kCuVSLAMAngularVarianceScale));
	propagated = scaleDiag.asDiagonal() * propagated * scaleDiag.asDiagonal();
	for(int i = 0; i < 3; ++i)
	{
		propagated(i, i) = std::max(propagated(i, i), kCuVSLAMMinLinearVariance);
		propagated(i + 3, i + 3) = std::max(propagated(i + 3, i + 3), kCuVSLAMMinAngularVariance);
	}
	propagated = 0.5 * (propagated + propagated.transpose());
	if(!propagated.allFinite())
	{
		UWARN("Could not propagate the cuVSLAM covariance");
		return cuvslamHighCovariance();
	}

	cv::Mat output(6, 6, CV_64FC1);
	for(int row = 0; row < 6; ++row)
	{
		for(int column = 0; column < 6; ++column)
		{
			output.at<double>(row, column) = propagated(row, column);
		}
	}
	if(lastValidCovariance)
	{
		*lastValidCovariance = output.clone();
	}
	return output;
}

}  // namespace rtabmap

#endif /* CUVSLAMCOVARIANCE_H_ */
