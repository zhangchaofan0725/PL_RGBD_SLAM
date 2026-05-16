#ifndef LINE_EXTRACTOR_H
#define LINE_EXTRACTOR_H

#include <vector>

#include <opencv2/opencv.hpp>

#include <line_descriptor_custom.hpp>

namespace ORB_SLAM3
{

class LineExtractor
{
public:
    static bool skUseLsdExtractor;

    static const int kBorderThreshold;
    static const int kNumOctavesForBdDefault;
    static const int kGaussianFilterSize;
    static const float kScaleFactorDefault;
    static float skSigma0;

    LineExtractor(int numLineFeatures, cv::line_descriptor_c::LSDDetectorC::LSDOptions& options);
    ~LineExtractor() = default;

    void SetOptions(cv::line_descriptor_c::LSDDetectorC::LSDOptions& options);

    void operator()(const cv::Mat& image,
                    std::vector<cv::line_descriptor_c::KeyLine>& keylines,
                    cv::Mat& descriptors);

    int GetLevels() const
    {
        return mnLevels;
    }

    float GetScaleFactor() const
    {
        return mfScaleFactor;
    }

    const std::vector<float>& GetScaleFactors() const
    {
        return mvScaleFactor;
    }

    const std::vector<float>& GetInverseScaleFactors() const
    {
        return mvInvScaleFactor;
    }

    const std::vector<float>& GetScaleSigmaSquares() const
    {
        return mvLevelSigma2;
    }

    const std::vector<float>& GetInverseScaleSigmaSquares() const
    {
        return mvInvLevelSigma2;
    }

    void SetGaussianPyramid(const std::vector<cv::Mat>& pyramid,
                            int numOctaves,
                            float scale,
                            int borderX = 0,
                            int borderY = 0);

private:
    void detectLineFeatures(const cv::Mat& image,
                            std::vector<cv::line_descriptor_c::KeyLine>& lines,
                            cv::Mat& descriptors,
                            double minLineLength);

    int mnLineFeatures;
    cv::line_descriptor_c::LSDDetectorC::LSDOptions mOptions;
    cv::Ptr<cv::line_descriptor_c::BinaryDescriptor> mBinaryDescriptor;
    cv::Ptr<cv::line_descriptor_c::LSDDetectorC> mLsdDetector;

    double mdSigmaScale;

    int mnLevels;
    float mfScaleFactor;
    std::vector<float> mvScaleFactor;
    std::vector<float> mvInvScaleFactor;
    std::vector<float> mvLevelSigma2;
    std::vector<float> mvInvLevelSigma2;
};

} // namespace ORB_SLAM3

#endif // LINE_EXTRACTOR_H
