#ifndef LINE_PROJECTION_H
#define LINE_PROJECTION_H

#include <algorithm>
#include <cmath>

#include "MapLine.h"

#include "Eigen/Core"

namespace ORB_SLAM3
{

struct Line2DRepresentation
{
    Line2DRepresentation()
        : theta(0.0f), nx(0.0f), ny(0.0f), d(0.0f)
    {
    }

    float theta;
    float nx;
    float ny;
    float d;
};

inline bool GetLine2DRepresentationNoTheta(const float xs,
                                           const float ys,
                                           const float xe,
                                           const float ye,
                                           Line2DRepresentation& lineRepresentation)
{
    lineRepresentation.nx = ye - ys;
    lineRepresentation.ny = xs - xe;

    if(lineRepresentation.nx < 0.0f ||
       (std::fabs(lineRepresentation.nx) < 1e-6f && lineRepresentation.ny < 0.0f))
    {
        lineRepresentation.nx *= -1.0f;
        lineRepresentation.ny *= -1.0f;
    }

    const float normSq = lineRepresentation.nx * lineRepresentation.nx +
                         lineRepresentation.ny * lineRepresentation.ny;
    if(normSq < 1e-10f)
        return false;

    const float normInv = 1.0f / std::sqrt(normSq);
    lineRepresentation.nx *= normInv;
    lineRepresentation.ny *= normInv;
    lineRepresentation.d = lineRepresentation.nx * xe + lineRepresentation.ny * ye;
    return true;
}

inline bool GetLine2DRepresentation(const float xs,
                                    const float ys,
                                    const float xe,
                                    const float ye,
                                    Line2DRepresentation& lineRepresentation)
{
    if(!GetLine2DRepresentationNoTheta(xs, ys, xe, ye, lineRepresentation))
        return false;

    lineRepresentation.theta = std::atan2(lineRepresentation.ny, lineRepresentation.nx);
    return true;
}

inline float GetLineRepresentationAngleDifference(const Line2DRepresentation& lhs,
                                                  const Line2DRepresentation& rhs)
{
    float normalsDot = lhs.nx * rhs.nx + lhs.ny * rhs.ny;
    normalsDot = std::max(-1.0f, std::min(1.0f, normalsDot));
    return std::acos(std::fabs(normalsDot));
}

inline float GetLineRepresentationDistanceDifference(const Line2DRepresentation& lhs,
                                                     const Line2DRepresentation& rhs)
{
    const float normalsDot = lhs.nx * rhs.nx + lhs.ny * rhs.ny;
    return std::fabs(normalsDot >= 0.0f ? (lhs.d - rhs.d) : (lhs.d + rhs.d));
}

inline bool IsLineRepresentationCompatible(const Line2DRepresentation& query,
                                           const Line2DRepresentation& candidate,
                                           const float dtheta,
                                           const float dd)
{
    return GetLineRepresentationAngleDifference(query, candidate) <= dtheta &&
           GetLineRepresentationDistanceDifference(query, candidate) <= dd;
}

class FrameTransformsForLineProjection
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    FrameTransformsForLineProjection() = default;

    template<typename FrameType>
    explicit FrameTransformsForLineProjection(const FrameType& F)
    {
        const auto Tcw = const_cast<FrameType&>(F).GetPose();
        mRcw = Tcw.rotationMatrix();
        mtcw = Tcw.translation();
    }

    FrameTransformsForLineProjection(const Eigen::Matrix3f& Rcw, const Eigen::Vector3f& tcw)
        : mRcw(Rcw), mtcw(tcw)
    {
    }

    Eigen::Matrix3f mRcw;
    Eigen::Vector3f mtcw;
};

class LineProjection
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    LineProjection()
        : uS(0.0f), vS(0.0f), invSz(0.0f),
          uE(0.0f), vE(0.0f), invEz(0.0f),
          uM(0.0f), vM(0.0f), distMiddlePoint(0.0f), projectedLength(0.0f)
    {
    }

    template<typename FrameType>
    bool ProjectLineWithCheck(const MapLine* pML,
                              const FrameType& F,
                              const FrameTransformsForLineProjection& frameTfs,
                              bool bRight = false)
    {
        static const float kMinDepth = 1e-6f;
        static const float kMinProjectedLength = 8.0f;
        static const float kBorderMargin = 25.0f;

        if(bRight || !pML || pML->isBad() || !F.mpCamera)
            return false;

        Eigen::Vector3f p3DSw;
        Eigen::Vector3f p3DEw;
        pML->GetWorldEndpoints(p3DSw, p3DEw);
        p3DMw = 0.5f * (p3DSw + p3DEw);

        const Eigen::Vector3f p3DMc = frameTfs.mRcw * p3DMw + frameTfs.mtcw;
        if(p3DMc(2) <= kMinDepth)
            return false;

        const Eigen::Vector2f uvM = F.mpCamera->project(p3DMc);
        uM = uvM(0);
        vM = uvM(1);
        if(uM < F.mnMinX || uM > F.mnMaxX || vM < F.mnMinY || vM > F.mnMaxY)
            return false;

        distMiddlePoint = p3DMc.norm();
        if(distMiddlePoint < pML->GetMinDistanceInvariance() ||
           distMiddlePoint > pML->GetMaxDistanceInvariance())
            return false;

        const Eigen::Vector3f p3DSc = frameTfs.mRcw * p3DSw + frameTfs.mtcw;
        const Eigen::Vector3f p3DEc = frameTfs.mRcw * p3DEw + frameTfs.mtcw;
        if(p3DSc(2) <= kMinDepth || p3DEc(2) <= kMinDepth)
            return false;

        invSz = 1.0f / p3DSc(2);
        invEz = 1.0f / p3DEc(2);

        const Eigen::Vector2f uvS = F.mpCamera->project(p3DSc);
        const Eigen::Vector2f uvE = F.mpCamera->project(p3DEc);
        uS = uvS(0);
        vS = uvS(1);
        uE = uvE(0);
        vE = uvE(1);

        projectedLength = std::sqrt((uS - uE) * (uS - uE) + (vS - vE) * (vS - vE));
        if(projectedLength < kMinProjectedLength)
            return false;

        const float minX = F.mnMinX - kBorderMargin;
        const float maxX = F.mnMaxX + kBorderMargin;
        const float minY = F.mnMinY - kBorderMargin;
        const float maxY = F.mnMaxY + kBorderMargin;
        if((uS < minX && uE < minX) || (uS > maxX && uE > maxX))
            return false;
        if((vS < minY && vE < minY) || (vS > maxY && vE > maxY))
            return false;

        return GetLine2DRepresentation(uS, vS, uE, vE, lineRepresentation);
    }

    float uS;
    float vS;
    float invSz;
    float uE;
    float vE;
    float invEz;
    float uM;
    float vM;
    float distMiddlePoint;
    float projectedLength;
    Eigen::Vector3f p3DMw;
    Line2DRepresentation lineRepresentation;
};

} // namespace ORB_SLAM3

#endif // LINE_PROJECTION_H
