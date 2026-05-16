#ifndef ORB_SLAM3_OPTIMIZABLE_LINE_TYPES_H
#define ORB_SLAM3_OPTIMIZABLE_LINE_TYPES_H

#include "Thirdparty/g2o/g2o/core/base_binary_edge.h"
#include "Thirdparty/g2o/g2o/core/base_unary_edge.h"
#include "Thirdparty/g2o/g2o/core/base_vertex.h"
#include "Thirdparty/g2o/g2o/types/types_six_dof_expmap.h"

#include <algorithm>
#include <cmath>
#include <Eigen/Geometry>

#include "CameraModels/GeometricCamera.h"

namespace ORB_SLAM3
{

using LineVector6d = Eigen::Matrix<double, 6, 1>;

namespace LineOptimization
{

constexpr double kMinObservedLineLength = 1e-9;

inline bool IsFiniteVector3d(const Eigen::Vector3d& value)
{
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

inline double ComputeRgbdEndpointResidual(const Eigen::Vector3d& pointCam,
                                          const Eigen::Vector3d& backprojSelf,
                                          const Eigen::Vector3d& backprojOther,
                                          const double invObservedLineLength,
                                          const double muWeight)
{
    const Eigen::Vector3d deltaSelf = pointCam - backprojSelf;
    const Eigen::Vector3d deltaOther = pointCam - backprojOther;
    return deltaSelf.cross(deltaOther).norm() * invObservedLineLength +
           muWeight * deltaSelf.norm();
}

inline void AlignObservedBackprojections(const Eigen::Vector3d& firstMapEndpointCam,
                                         const Eigen::Vector3d& secondMapEndpointCam,
                                         Eigen::Vector3d& firstBackproj,
                                         Eigen::Vector3d& secondBackproj)
{
    const Eigen::Vector3d mapDirection = firstMapEndpointCam - secondMapEndpointCam;
    const Eigen::Vector3d observedDirection = firstBackproj - secondBackproj;
    if(mapDirection.dot(observedDirection) < 0.0)
        std::swap(firstBackproj, secondBackproj);
}

} // namespace LineOptimization

class VertexLine3D : public g2o::BaseVertex<6, LineVector6d>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    VertexLine3D() = default;

    bool read(std::istream& is) override
    {
        for(int i = 0; i < 6; ++i)
            is >> _estimate[i];
        return true;
    }

    bool write(std::ostream& os) const override
    {
        const LineVector6d line = estimate();
        for(int i = 0; i < 6; ++i)
            os << line[i] << " ";
        return os.good();
    }

    void setToOriginImpl() override
    {
        _estimate.setZero();
    }

    void oplusImpl(const double* update) override
    {
        Eigen::Map<const LineVector6d> delta(update);
        _estimate += delta;
    }

    void setInitialLength(const double length) { initialLength = length; }
    bool HasFiniteEstimate() const { return LineOptimization::IsFiniteVector3d(_estimate.head<3>()) && LineOptimization::IsFiniteVector3d(_estimate.tail<3>()); }
    bool HasReasonableLength(const double factor = 4.0) const { if(initialLength <= 0.0) return true; const double currentLength = (_estimate.head<3>() - _estimate.tail<3>()).norm(); return std::isfinite(currentLength) && currentLength <= factor * initialLength && currentLength >= initialLength / factor; }

    double initialLength = 0.0;
};

class EdgeSE3ProjectLineOnlyPose : public g2o::BaseUnaryEdge<2, Eigen::Vector3d, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeSE3ProjectLineOnlyPose() = default;

    bool read(std::istream& is) override
    {
        return false;
    }

    bool write(std::ostream& os) const override
    {
        return false;
    }

    void computeError() override
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        if(!pVertex || !pCamera)
        {
            _error.setZero();
            return;
        }

        const g2o::SE3Quat& Tcw = pVertex->estimate();
        const Eigen::Vector2d projStart = pCamera->project(Tcw.map(XSw));
        const Eigen::Vector2d projEnd = pCamera->project(Tcw.map(XEw));

        _error[0] = _measurement[0] * projStart[0] + _measurement[1] * projStart[1] + _measurement[2];
        _error[1] = _measurement[0] * projEnd[0] + _measurement[1] * projEnd[1] + _measurement[2];
    }

    bool isStartDepthPositive() const
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        return pVertex && (pVertex->estimate().map(XSw))(2) > 0.0;
    }

    bool isEndDepthPositive() const
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        return pVertex && (pVertex->estimate().map(XEw))(2) > 0.0;
    }

    bool areDepthsPositive() const
    {
        return isStartDepthPositive() && isEndDepthPositive();
    }

    void getMapLineProjections(Eigen::Vector2d& projStart, Eigen::Vector2d& projEnd) const
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        if(!pVertex || !pCamera)
        {
            projStart.setZero();
            projEnd.setZero();
            return;
        }

        const g2o::SE3Quat& Tcw = pVertex->estimate();
        projStart = pCamera->project(Tcw.map(XSw));
        projEnd = pCamera->project(Tcw.map(XEw));
    }

    Eigen::Vector3d XSw;
    Eigen::Vector3d XEw;
    GeometricCamera* pCamera = nullptr;
};

class EdgeSE3ProjectStereoLineOnlyPose : public g2o::BaseUnaryEdge<4, Eigen::Vector3d, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeSE3ProjectStereoLineOnlyPose() = default;

    bool read(std::istream& is) override { return false; }
    bool write(std::ostream& os) const override { return false; }

    void setBackprojections(const Eigen::Vector3d& startBackproj, const Eigen::Vector3d& endBackproj)
    {
        XScBackproj = startBackproj;
        XEcBackproj = endBackproj;
        const double observedLength = (XScBackproj - XEcBackproj).norm();
        lineLengthInv = 1.0 / std::max(observedLength, LineOptimization::kMinObservedLineLength);
    }

    void alignBackprojections()
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        if(!pVertex)
            return;

        const g2o::SE3Quat& Tcw = pVertex->estimate();
        LineOptimization::AlignObservedBackprojections(Tcw.map(XSw), Tcw.map(XEw), XScBackproj, XEcBackproj);
    }

    void computeError() override
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        if(!pVertex || !pCamera)
        {
            _error.setZero();
            return;
        }

        const g2o::SE3Quat& Tcw = pVertex->estimate();
        const Eigen::Vector3d XSc = Tcw.map(XSw);
        const Eigen::Vector3d XEc = Tcw.map(XEw);
        const Eigen::Vector2d projStart = pCamera->project(XSc);
        const Eigen::Vector2d projEnd = pCamera->project(XEc);

        _error[0] = _measurement[0] * projStart[0] + _measurement[1] * projStart[1] + _measurement[2];
        _error[1] = _measurement[0] * projEnd[0] + _measurement[1] * projEnd[1] + _measurement[2];
        _error[2] = LineOptimization::ComputeRgbdEndpointResidual(XSc, XScBackproj, XEcBackproj, lineLengthInv, muWeight);
        _error[3] = LineOptimization::ComputeRgbdEndpointResidual(XEc, XEcBackproj, XScBackproj, lineLengthInv, muWeight);
    }

    bool isStartDepthPositive() const
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        return pVertex && (pVertex->estimate().map(XSw))(2) > 0.0;
    }

    bool isEndDepthPositive() const
    {
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        return pVertex && (pVertex->estimate().map(XEw))(2) > 0.0;
    }

    bool areDepthsPositive() const { return isStartDepthPositive() && isEndDepthPositive(); }

    Eigen::Vector3d XSw;
    Eigen::Vector3d XEw;
    Eigen::Vector3d XScBackproj = Eigen::Vector3d::Zero();
    Eigen::Vector3d XEcBackproj = Eigen::Vector3d::Zero();
    GeometricCamera* pCamera = nullptr;
    double lineLengthInv = 1.0;
    double muWeight = 0.5;
};

class EdgeSE3ProjectLine : public g2o::BaseBinaryEdge<2, Eigen::Vector3d, VertexLine3D, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeSE3ProjectLine() = default;

    bool read(std::istream& is) override { return false; }
    bool write(std::ostream& os) const override { return false; }

    void computeError() override
    {
        const VertexLine3D* pLine = static_cast<const VertexLine3D*>(_vertices[0]);
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
        if(!pLine || !pVertex || !pCamera)
        {
            _error.setZero();
            return;
        }

        const LineVector6d& line = pLine->estimate();
        const g2o::SE3Quat& Tcw = pVertex->estimate();
        const Eigen::Vector2d projStart = pCamera->project(Tcw.map(line.head<3>()));
        const Eigen::Vector2d projEnd = pCamera->project(Tcw.map(line.tail<3>()));

        _error[0] = _measurement[0] * projStart[0] + _measurement[1] * projStart[1] + _measurement[2];
        _error[1] = _measurement[0] * projEnd[0] + _measurement[1] * projEnd[1] + _measurement[2];
    }

    bool areDepthsPositive() const
    {
        const VertexLine3D* pLine = static_cast<const VertexLine3D*>(_vertices[0]);
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
        if(!pLine || !pVertex)
            return false;

        const LineVector6d& line = pLine->estimate();
        return (pVertex->estimate().map(line.head<3>()))(2) > 0.0 &&
               (pVertex->estimate().map(line.tail<3>()))(2) > 0.0;
    }

    GeometricCamera* pCamera = nullptr;
};

class EdgeSE3ProjectStereoLine : public g2o::BaseBinaryEdge<4, Eigen::Vector3d, VertexLine3D, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeSE3ProjectStereoLine() = default;

    bool read(std::istream& is) override { return false; }
    bool write(std::ostream& os) const override { return false; }

    void setBackprojections(const Eigen::Vector3d& startBackproj, const Eigen::Vector3d& endBackproj)
    {
        XScBackproj = startBackproj;
        XEcBackproj = endBackproj;
        const double observedLength = (XScBackproj - XEcBackproj).norm();
        lineLengthInv = 1.0 / std::max(observedLength, LineOptimization::kMinObservedLineLength);
    }

    void alignBackprojections()
    {
        const VertexLine3D* pLine = static_cast<const VertexLine3D*>(_vertices[0]);
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
        if(!pLine || !pVertex)
            return;

        const LineVector6d& line = pLine->estimate();
        const g2o::SE3Quat& Tcw = pVertex->estimate();
        LineOptimization::AlignObservedBackprojections(Tcw.map(line.head<3>()), Tcw.map(line.tail<3>()), XScBackproj, XEcBackproj);
    }

    void computeError() override
    {
        const VertexLine3D* pLine = static_cast<const VertexLine3D*>(_vertices[0]);
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
        if(!pLine || !pVertex || !pCamera)
        {
            _error.setZero();
            return;
        }

        const LineVector6d& line = pLine->estimate();
        const g2o::SE3Quat& Tcw = pVertex->estimate();
        const Eigen::Vector3d mapStartCam = Tcw.map(line.head<3>());
        const Eigen::Vector3d mapEndCam = Tcw.map(line.tail<3>());
        const Eigen::Vector2d projStart = pCamera->project(mapStartCam);
        const Eigen::Vector2d projEnd = pCamera->project(mapEndCam);

        _error[0] = _measurement[0] * projStart[0] + _measurement[1] * projStart[1] + _measurement[2];
        _error[1] = _measurement[0] * projEnd[0] + _measurement[1] * projEnd[1] + _measurement[2];
        _error[2] = LineOptimization::ComputeRgbdEndpointResidual(mapStartCam, XScBackproj, XEcBackproj, lineLengthInv, muWeight);
        _error[3] = LineOptimization::ComputeRgbdEndpointResidual(mapEndCam, XEcBackproj, XScBackproj, lineLengthInv, muWeight);
    }

    bool areDepthsPositive() const
    {
        const VertexLine3D* pLine = static_cast<const VertexLine3D*>(_vertices[0]);
        const g2o::VertexSE3Expmap* pVertex = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
        if(!pLine || !pVertex)
            return false;

        const LineVector6d& line = pLine->estimate();
        return (pVertex->estimate().map(line.head<3>()))(2) > 0.0 &&
               (pVertex->estimate().map(line.tail<3>()))(2) > 0.0;
    }

    GeometricCamera* pCamera = nullptr;
    Eigen::Vector3d XScBackproj = Eigen::Vector3d::Zero();
    Eigen::Vector3d XEcBackproj = Eigen::Vector3d::Zero();
    double lineLengthInv = 1.0;
    double muWeight = 0.5;
};

} // namespace ORB_SLAM3

#endif // ORB_SLAM3_OPTIMIZABLE_LINE_TYPES_H
