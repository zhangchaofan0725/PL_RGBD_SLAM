#include "LineExtractor.h"

#include <algorithm>
#include <cmath>

namespace ORB_SLAM3
{

namespace
{

struct SortLinesByResponse
{
    bool operator()(const cv::line_descriptor_c::KeyLine& lhs,
                    const cv::line_descriptor_c::KeyLine& rhs) const
    {
        return lhs.response > rhs.response;
    }
};

class Border
{
public:
    Border(int minXIn, int maxXIn, int minYIn, int maxYIn)
        : minX(minXIn), maxX(maxXIn), minY(minYIn), maxY(maxYIn)
    {
    }

    int minX;
    int maxX;
    int minY;
    int maxY;
};

class BorderChecker
{
public:
    explicit BorderChecker(const Border& borderIn) : border(borderIn)
    {
    }

    bool operator()(const cv::line_descriptor_c::KeyLine& line) const
    {
        const float startX = line.startPointX;
        const float startY = line.startPointY;
        const float endX = line.endPointX;
        const float endY = line.endPointY;

        return ((startX < border.minX && endX < border.minX) ||
                (startX > border.maxX && endX > border.maxX) ||
                (startY < border.minY && endY < border.minY) ||
                (startY > border.maxY && endY > border.maxY));
    }

private:
    Border border;
};

} // namespace

bool LineExtractor::skUseLsdExtractor = false;

const int LineExtractor::kBorderThreshold = 5;
const int LineExtractor::kNumOctavesForBdDefault = 2;
const int LineExtractor::kGaussianFilterSize = 5;
const float LineExtractor::kScaleFactorDefault = std::sqrt(2.0f);
float LineExtractor::skSigma0 = 2.0f;

LineExtractor::LineExtractor(int numLineFeatures,
                             cv::line_descriptor_c::LSDDetectorC::LSDOptions& options)
    : mnLineFeatures(numLineFeatures),
      mOptions(options),
      mdSigmaScale(skSigma0),
      mnLevels(options.numOctaves),
      mfScaleFactor(options.scale)
{
    mvScaleFactor.resize(mnLevels);
    mvLevelSigma2.resize(mnLevels);
    mvScaleFactor[0] = 1.0f;
    mvLevelSigma2[0] = static_cast<float>(mdSigmaScale * mdSigmaScale);

    for(int i = 1; i < mnLevels; ++i)
    {
        mvScaleFactor[i] = mvScaleFactor[i - 1] * mfScaleFactor;
        mvLevelSigma2[i] = mvScaleFactor[i] * mvScaleFactor[i] * mvLevelSigma2[0];
    }

    mvInvScaleFactor.resize(mnLevels);
    mvInvLevelSigma2.resize(mnLevels);
    for(int i = 0; i < mnLevels; ++i)
    {
        mvInvScaleFactor[i] = 1.0f / mvScaleFactor[i];
        mvInvLevelSigma2[i] = 1.0f / mvLevelSigma2[i];
    }

    cv::line_descriptor_c::BinaryDescriptor::Params descriptorParams;
    descriptorParams.numOfOctave_ = mnLevels;
    descriptorParams.ksize_ = kGaussianFilterSize;
    descriptorParams.scaleFactor_ = options.scale;

    cv::line_descriptor_c::BinaryDescriptor::EDLineParam edLineParams;
    edLineParams.lineFitErrThreshold = options.lineFitErrThreshold;

    mBinaryDescriptor =
        cv::line_descriptor_c::BinaryDescriptor::createBinaryDescriptor(descriptorParams, edLineParams);

    if(skUseLsdExtractor)
    {
        mLsdDetector = cv::line_descriptor_c::LSDDetectorC::createLSDDetectorC(options);
    }
}

void LineExtractor::SetOptions(cv::line_descriptor_c::LSDDetectorC::LSDOptions& options)
{
    mOptions = options;
}

void LineExtractor::operator()(const cv::Mat& image,
                               std::vector<cv::line_descriptor_c::KeyLine>& keylines,
                               cv::Mat& descriptors)
{
    detectLineFeatures(image, keylines, descriptors, mOptions.min_length);
}

void LineExtractor::SetGaussianPyramid(const std::vector<cv::Mat>& pyramid,
                                       int numOctaves,
                                       float scale,
                                       int borderX,
                                       int borderY)
{
    mBinaryDescriptor->setGaussianPyramid(pyramid, numOctaves, scale, borderX, borderY);
    if(skUseLsdExtractor && mLsdDetector)
    {
        mLsdDetector->setGaussianPyramid(pyramid, numOctaves, scale, borderX, borderY);
    }
}

void LineExtractor::detectLineFeatures(const cv::Mat& image,
                                       std::vector<cv::line_descriptor_c::KeyLine>& lines,
                                       cv::Mat& descriptors,
                                       double minLineLength)
{
    mOptions.min_length = minLineLength;

    if(skUseLsdExtractor && mLsdDetector)
    {
        mLsdDetector->detect(image, lines, mOptions.scale, mOptions.numOctaves, mOptions);
    }
    else
    {
        mBinaryDescriptor->detect(image, lines);
    }

    if(lines.size() > static_cast<size_t>(mnLineFeatures) && mnLineFeatures != 0)
    {
        std::sort(lines.begin(), lines.end(), SortLinesByResponse());
        lines.resize(mnLineFeatures);
    }

    const Border border(kBorderThreshold,
                        image.cols - kBorderThreshold,
                        kBorderThreshold,
                        image.rows - kBorderThreshold);
    lines.erase(std::remove_if(lines.begin(), lines.end(), BorderChecker(border)), lines.end());

    bool cutByMinLength = false;
    size_t cutIndex = 0;
    for(size_t i = 0; i < lines.size(); ++i)
    {
        lines[i].class_id = static_cast<int>(i);
        if(lines[i].response < minLineLength)
        {
            cutByMinLength = true;
            cutIndex = i;
            break;
        }
    }

    if(cutByMinLength)
    {
        if(cutIndex > 0)
        {
            lines.resize(cutIndex);
        }
        else
        {
            lines.clear();
        }
    }

    if(lines.empty())
    {
        descriptors.release();
        return;
    }

    if(skUseLsdExtractor && mLsdDetector)
    {
        mBinaryDescriptor->compute(image, lines, descriptors, false, false);
    }
    else
    {
        mBinaryDescriptor->compute(image, lines, descriptors, false, true);
    }
}

} // namespace ORB_SLAM3
