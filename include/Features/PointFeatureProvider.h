#ifndef ORB_SLAM3_POINT_FEATURE_PROVIDER_H
#define ORB_SLAM3_POINT_FEATURE_PROVIDER_H

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <vector>

namespace ORB_SLAM3 {

struct PointFeatureSet {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    std::vector<int> lappingArea;
};

class PointFeatureProvider {
public:
    virtual ~PointFeatureProvider() = default;

    virtual int Extract(const cv::Mat& image,
                        const cv::Mat& mask,
                        const std::vector<int>& lappingArea,
                        PointFeatureSet& output) = 0;

    virtual int GetLevels() const = 0;
    virtual float GetScaleFactor() const = 0;
    virtual std::vector<float> GetScaleFactors() const = 0;
    virtual std::vector<float> GetInverseScaleFactors() const = 0;
    virtual std::vector<float> GetScaleSigmaSquares() const = 0;
    virtual std::vector<float> GetInverseScaleSigmaSquares() const = 0;

    virtual const std::vector<cv::Mat>& GetImagePyramid() const = 0;
};

}  // namespace ORB_SLAM3

#endif
