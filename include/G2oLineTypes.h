#ifndef ORB_SLAM3_G2O_LINE_TYPES_H
#define ORB_SLAM3_G2O_LINE_TYPES_H

#include "G2oTypes.h"

namespace ORB_SLAM3
{

class EdgeLineMonoOnlyPose : public g2o::BaseUnaryEdge<2, Eigen::Vector3d, VertexPose>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit EdgeLineMonoOnlyPose(int camIdx = 0)
        : mnCamIdx(camIdx)
    {
    }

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
        const VertexPose* pVertex = static_cast<const VertexPose*>(_vertices[0]);
        if(!pVertex)
        {
            _error.setZero();
            return;
        }

        const Eigen::Vector2d projStart = pVertex->estimate().Project(XSw, mnCamIdx);
        const Eigen::Vector2d projEnd = pVertex->estimate().Project(XEw, mnCamIdx);

        _error[0] = _measurement[0] * projStart[0] + _measurement[1] * projStart[1] + _measurement[2];
        _error[1] = _measurement[0] * projEnd[0] + _measurement[1] * projEnd[1] + _measurement[2];
    }

    bool areDepthsPositive() const
    {
        const VertexPose* pVertex = static_cast<const VertexPose*>(_vertices[0]);
        return pVertex &&
               pVertex->estimate().isDepthPositive(XSw, mnCamIdx) &&
               pVertex->estimate().isDepthPositive(XEw, mnCamIdx);
    }

    Eigen::Vector3d XSw;
    Eigen::Vector3d XEw;
    int mnCamIdx = 0;
};

} // namespace ORB_SLAM3

#endif // ORB_SLAM3_G2O_LINE_TYPES_H
