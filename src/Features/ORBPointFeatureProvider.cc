#include "Features/ORBPointFeatureProvider.h"

#include "ORBextractor.h"

namespace ORB_SLAM3 {

ORBPointFeatureProvider::ORBPointFeatureProvider(int nfeatures,
                                                 float scaleFactor,
                                                 int nlevels,
                                                 int iniThFAST,
                                                 int minThFAST)
    : mpExtractor(new ORBextractor(nfeatures, scaleFactor, nlevels, iniThFAST, minThFAST)) {}

ORBPointFeatureProvider::~ORBPointFeatureProvider() = default;

int ORBPointFeatureProvider::Extract(const cv::Mat& image,
                                     const cv::Mat& mask,
                                     const std::vector<int>& lappingArea,
                                     PointFeatureSet& output) {
    output.keypoints.clear();
    output.descriptors.release();
    output.lappingArea = lappingArea;
    return (*mpExtractor)(image, mask, output.keypoints, output.descriptors, output.lappingArea);
}

int ORBPointFeatureProvider::GetLevels() const {
    return mpExtractor->GetLevels();
}

float ORBPointFeatureProvider::GetScaleFactor() const {
    return mpExtractor->GetScaleFactor();
}

std::vector<float> ORBPointFeatureProvider::GetScaleFactors() const {
    return mpExtractor->GetScaleFactors();
}

std::vector<float> ORBPointFeatureProvider::GetInverseScaleFactors() const {
    return mpExtractor->GetInverseScaleFactors();
}

std::vector<float> ORBPointFeatureProvider::GetScaleSigmaSquares() const {
    return mpExtractor->GetScaleSigmaSquares();
}

std::vector<float> ORBPointFeatureProvider::GetInverseScaleSigmaSquares() const {
    return mpExtractor->GetInverseScaleSigmaSquares();
}

const std::vector<cv::Mat>& ORBPointFeatureProvider::GetImagePyramid() const {
    return mpExtractor->mvImagePyramid;
}

ORBextractor* ORBPointFeatureProvider::GetRawExtractor() {
    return mpExtractor.get();
}

const ORBextractor* ORBPointFeatureProvider::GetRawExtractor() const {
    return mpExtractor.get();
}

}  // namespace ORB_SLAM3
