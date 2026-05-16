#ifndef ORB_SLAM3_ORB_POINT_FEATURE_PROVIDER_H
#define ORB_SLAM3_ORB_POINT_FEATURE_PROVIDER_H

#include "Features/PointFeatureProvider.h"

#include <memory>

namespace ORB_SLAM3 {

class ORBextractor;

class ORBPointFeatureProvider : public PointFeatureProvider {
public:
    ORBPointFeatureProvider(int nfeatures,
                            float scaleFactor,
                            int nlevels,
                            int iniThFAST,
                            int minThFAST);
    ~ORBPointFeatureProvider() override;

    int Extract(const cv::Mat& image,
                const cv::Mat& mask,
                const std::vector<int>& lappingArea,
                PointFeatureSet& output) override;

    int GetLevels() const override;
    float GetScaleFactor() const override;
    std::vector<float> GetScaleFactors() const override;
    std::vector<float> GetInverseScaleFactors() const override;
    std::vector<float> GetScaleSigmaSquares() const override;
    std::vector<float> GetInverseScaleSigmaSquares() const override;
    const std::vector<cv::Mat>& GetImagePyramid() const override;

    ORBextractor* GetRawExtractor();
    const ORBextractor* GetRawExtractor() const;

private:
    std::unique_ptr<ORBextractor> mpExtractor;
};

}  // namespace ORB_SLAM3

#endif
