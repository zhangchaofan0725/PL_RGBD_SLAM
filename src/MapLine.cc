#include "MapLine.h"

#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "ORBmatcher.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <vector>

namespace ORB_SLAM3
{

namespace
{

int ClampOctave(int octave, size_t numLevels)
{
    if(numLevels == 0)
        return 0;

    return std::max(0, std::min(octave, static_cast<int>(numLevels) - 1));
}

float GetScaleFactorAtLevel(const std::vector<float>& scaleFactors, int octave)
{
    if(scaleFactors.empty())
        return 1.0f;

    return scaleFactors[ClampOctave(octave, scaleFactors.size())];
}

int GetKeyFrameLineScaleLevel(const KeyFrame* pKF, int leftIndex, int rightIndex)
{
    if(!pKF || pKF->mvKeyLines.empty())
        return 0;

    int scaleLevel = -1;
    if(leftIndex >= 0 && leftIndex < pKF->NLines && leftIndex < static_cast<int>(pKF->mvKeyLines.size()))
        scaleLevel = pKF->mvKeyLines[leftIndex].octave;

    if(rightIndex >= 0 && rightIndex < pKF->NLines && rightIndex < static_cast<int>(pKF->mvKeyLines.size()))
    {
        const int rightLevel = pKF->mvKeyLines[rightIndex].octave;
        if(scaleLevel == -1 || rightLevel < scaleLevel)
            scaleLevel = rightLevel;
    }

    return ClampOctave(scaleLevel == -1 ? 0 : scaleLevel, pKF->mvScaleFactors.size());
}

int GetFrameLineScaleLevel(const Frame* pFrame, int idx)
{
    if(!pFrame || idx < 0 || idx >= pFrame->Nlines || idx >= static_cast<int>(pFrame->mvKeyLines.size()))
        return 0;

    return ClampOctave(pFrame->mvKeyLines[idx].octave, pFrame->mvScaleFactors.size());
}

} // namespace


long unsigned int MapLine::nNextId = 0;
std::mutex MapLine::mGlobalMutex;

MapLine::MapLine()
    : mnId(0), mnFirstKFid(-1), mnFirstFrame(-1), nObs(0), mnTrackReferenceForFrame(0),
      mnLastFrameSeen(0), mnBALocalForKF(0), mnFuseCandidateForKF(0), mnOriginMapId(0),
      mfLength(0.0f), mpRefKF(nullptr), mnVisible(1), mnFound(1), mpMap(nullptr), mbBad(false),
      mpReplaced(nullptr), mfMinDistance(0.0f), mfMaxDistance(0.0f)
{
    mWorldPosStart.setZero();
    mWorldPosEnd.setZero();
    mNormalVector.setZero();
    mnId = nNextId++;
}

MapLine::MapLine(const Eigen::Vector3f &startPos, const Eigen::Vector3f &endPos, KeyFrame* pRefKF, Map* pMap)
    : mnFirstKFid(pRefKF ? static_cast<long int>(pRefKF->mnId) : -1),
      mnFirstFrame(pRefKF ? static_cast<long int>(pRefKF->mnFrameId) : -1),
      nObs(0), mnTrackReferenceForFrame(0), mnLastFrameSeen(0), mnBALocalForKF(0), mnFuseCandidateForKF(0),
      mnOriginMapId(pMap ? pMap->GetId() : 0), mfLength(0.0f), mpRefKF(pRefKF), mnVisible(1), mnFound(1),
      mpMap(pMap), mbBad(false), mpReplaced(nullptr), mfMinDistance(0.0f), mfMaxDistance(0.0f)
{
    SetWorldEndpoints(startPos, endPos);
    mNormalVector.setZero();

    if(mpMap)
    {
        std::unique_lock<std::mutex> lock(mpMap->mMutexLineCreation);
        mnId = nNextId++;
    }
    else
    {
        mnId = nNextId++;
    }
}

MapLine::MapLine(const Eigen::Vector3f &startPos, const Eigen::Vector3f &endPos, Map* pMap, Frame* pFrame, const int &idxF)
    : mnFirstKFid(-1), mnFirstFrame(pFrame ? static_cast<long int>(pFrame->mnId) : -1), nObs(0), mnTrackReferenceForFrame(0),
      mnLastFrameSeen(0), mnBALocalForKF(0), mnFuseCandidateForKF(0), mnOriginMapId(pMap ? pMap->GetId() : 0),
      mfLength(0.0f), mpRefKF(nullptr), mnVisible(1), mnFound(1), mpMap(pMap), mbBad(false), mpReplaced(nullptr),
      mfMinDistance(0.0f), mfMaxDistance(0.0f)
{
    SetWorldEndpoints(startPos, endPos);

    Eigen::Vector3f cameraCenter = pFrame ? pFrame->GetCameraCenter() : Eigen::Vector3f::Zero();
    const Eigen::Vector3f middle = 0.5f * (mWorldPosStart + mWorldPosEnd);
    const Eigen::Vector3f normal = middle - cameraCenter;
    if(normal.norm() > 1e-6f)
        mNormalVector = normal.normalized();
    else
        mNormalVector.setZero();

    const int scaleLevel = GetFrameLineScaleLevel(pFrame, idxF);
    const float levelScaleFactor = pFrame ? GetScaleFactorAtLevel(pFrame->mvScaleFactors, scaleLevel) : 1.0f;
    const float lastScaleFactor = pFrame ? GetScaleFactorAtLevel(pFrame->mvScaleFactors, pFrame->mnScaleLevels - 1) : 1.0f;
    const float safeLastScaleFactor = lastScaleFactor > 0.0f ? lastScaleFactor : 1.0f;
    const float startDist = (mWorldPosStart - cameraCenter).norm();
    const float endDist = (mWorldPosEnd - cameraCenter).norm();
    mfMaxDistance = std::max(startDist, endDist) * levelScaleFactor;
    mfMinDistance = std::min(startDist, endDist) * levelScaleFactor / safeLastScaleFactor;

    if(pFrame && idxF >= 0 && idxF < pFrame->mLineDescriptors.rows)
        pFrame->mLineDescriptors.row(idxF).copyTo(mDescriptor);

    if(mpMap)
    {
        std::unique_lock<std::mutex> lock(mpMap->mMutexLineCreation);
        mnId = nNextId++;
    }
    else
    {
        mnId = nNextId++;
    }
}

void MapLine::SetWorldEndpoints(const Eigen::Vector3f &startPos, const Eigen::Vector3f &endPos)
{
    std::unique_lock<std::mutex> lock2(mGlobalMutex);
    std::unique_lock<std::mutex> lock(mMutexPos);
    mWorldPosStart = startPos;
    mWorldPosEnd = endPos;
    mfLength = (mWorldPosEnd - mWorldPosStart).norm();
}

void MapLine::GetWorldEndpoints(Eigen::Vector3f &startPos, Eigen::Vector3f &endPos) const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    startPos = mWorldPosStart;
    endPos = mWorldPosEnd;
}

Eigen::Vector3f MapLine::GetWorldPosStart() const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    return mWorldPosStart;
}

Eigen::Vector3f MapLine::GetWorldPosEnd() const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    return mWorldPosEnd;
}

Eigen::Vector3f MapLine::GetNormal() const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    return mNormalVector;
}

float MapLine::GetLength() const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    return mfLength;
}

KeyFrame* MapLine::GetReferenceKeyFrame() const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    return mpRefKF;
}

std::map<KeyFrame*, std::tuple<int,int>> MapLine::GetObservations() const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    return mObservations;
}

int MapLine::Observations() const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    return nObs;
}

void MapLine::AddObservation(KeyFrame* pKF, int idx)
{
    if(!pKF)
        return;

    std::unique_lock<std::mutex> lock(mMutexFeatures);
    std::tuple<int,int> indexes(-1, -1);
    auto it = mObservations.find(pKF);
    if(it != mObservations.end())
        indexes = it->second;

    if(pKF->NLeft != -1 && idx >= pKF->NLeft)
        std::get<1>(indexes) = idx;
    else
        std::get<0>(indexes) = idx;

    const bool bNewAssociation = (it == mObservations.end() || it->second != indexes);
    mObservations[pKF] = indexes;

    if(!bNewAssociation)
        return;

    const bool bLineDepthAvailable = idx >= 0 &&
        idx < static_cast<int>(pKF->mvuRightLineStart.size()) &&
        idx < static_cast<int>(pKF->mvuRightLineEnd.size()) &&
        pKF->mvuRightLineStart[idx] >= 0.0f &&
        pKF->mvuRightLineEnd[idx] >= 0.0f;

    if(bLineDepthAvailable)
        nObs += 2;
    else
        nObs++;
}

void MapLine::EraseObservation(KeyFrame* pKF)
{
    if(!pKF)
        return;

    bool bBad = false;
    {
        std::unique_lock<std::mutex> lock(mMutexFeatures);
        auto it = mObservations.find(pKF);
        if(it == mObservations.end())
            return;

        const int leftIndex = std::get<0>(it->second);
        const int rightIndex = std::get<1>(it->second);

        if(leftIndex != -1)
        {
            const bool bLineDepthAvailable =
                leftIndex < static_cast<int>(pKF->mvuRightLineStart.size()) &&
                leftIndex < static_cast<int>(pKF->mvuRightLineEnd.size()) &&
                pKF->mvuRightLineStart[leftIndex] >= 0.0f &&
                pKF->mvuRightLineEnd[leftIndex] >= 0.0f;
            nObs -= bLineDepthAvailable ? 2 : 1;
        }
        if(rightIndex != -1)
            nObs--;

        mObservations.erase(it);

        if(mpRefKF == pKF)
            mpRefKF = mObservations.empty() ? nullptr : mObservations.begin()->first;

        if(nObs <= 2)
            bBad = true;
    }

    if(bBad)
        SetBadFlag();
}

std::tuple<int,int> MapLine::GetIndexInKeyFrame(KeyFrame* pKF) const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    auto it = mObservations.find(pKF);
    if(it != mObservations.end())
        return it->second;
    return std::tuple<int,int>(-1, -1);
}

bool MapLine::IsInKeyFrame(KeyFrame* pKF) const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    return mObservations.count(pKF) > 0;
}

void MapLine::SetBadFlag()
{
    std::map<KeyFrame*, std::tuple<int,int>> observations;
    {
        std::unique_lock<std::mutex> lock1(mMutexFeatures);
        std::unique_lock<std::mutex> lock2(mMutexPos);
        mbBad = true;
        observations = mObservations;
        mObservations.clear();
    }

    for(const auto &entry : observations)
    {
        KeyFrame* pKF = entry.first;
        const int leftIndex = std::get<0>(entry.second);
        const int rightIndex = std::get<1>(entry.second);
        if(leftIndex != -1)
            pKF->EraseMapLineMatch(leftIndex);
        if(rightIndex != -1)
            pKF->EraseMapLineMatch(rightIndex);
    }

    Map* pMap = GetMap();
    if(pMap)
        pMap->EraseMapLine(this);
}

bool MapLine::isBad() const
{
    std::unique_lock<std::mutex> lock1(mMutexFeatures, std::defer_lock);
    std::unique_lock<std::mutex> lock2(mMutexPos, std::defer_lock);
    std::lock(lock1, lock2);
    return mbBad;
}

void MapLine::Replace(MapLine* pML)
{
    if(!pML || pML->mnId == mnId)
        return;

    int nVisible = 0;
    int nFound = 0;
    std::map<KeyFrame*, std::tuple<int,int>> observations;
    {
        std::unique_lock<std::mutex> lock1(mMutexFeatures);
        std::unique_lock<std::mutex> lock2(mMutexPos);
        observations = mObservations;
        mObservations.clear();
        mbBad = true;
        nVisible = mnVisible;
        nFound = mnFound;
        mpReplaced = pML;
    }

    for(const auto &entry : observations)
    {
        KeyFrame* pKF = entry.first;
        const int leftIndex = std::get<0>(entry.second);
        const int rightIndex = std::get<1>(entry.second);

        if(!pML->IsInKeyFrame(pKF))
        {
            if(leftIndex != -1)
            {
                pKF->ReplaceMapLineMatch(leftIndex, pML);
                pML->AddObservation(pKF, leftIndex);
            }
            if(rightIndex != -1)
            {
                pKF->ReplaceMapLineMatch(rightIndex, pML);
                pML->AddObservation(pKF, rightIndex);
            }
        }
        else
        {
            if(leftIndex != -1)
                pKF->EraseMapLineMatch(leftIndex);
            if(rightIndex != -1)
                pKF->EraseMapLineMatch(rightIndex);
        }
    }

    pML->IncreaseFound(nFound);
    pML->IncreaseVisible(nVisible);
    pML->ComputeDistinctiveDescriptors();
    pML->UpdateNormalAndDepth();

    Map* pMap = GetMap();
    if(pMap)
        pMap->EraseMapLine(this);
}

MapLine* MapLine::GetReplaced() const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    return mpReplaced;
}

void MapLine::IncreaseVisible(int n)
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    mnVisible += n;
}

void MapLine::IncreaseFound(int n)
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    mnFound += n;
}

float MapLine::GetFoundRatio() const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    if(mnVisible <= 0)
        return 0.0f;
    return static_cast<float>(mnFound) / static_cast<float>(mnVisible);
}

void MapLine::ComputeDistinctiveDescriptors()
{
    std::vector<cv::Mat> descriptors;
    std::map<KeyFrame*, std::tuple<int,int>> observations;

    {
        std::unique_lock<std::mutex> lock(mMutexFeatures);
        if(mbBad)
            return;
        observations = mObservations;
    }

    if(observations.empty())
        return;

    descriptors.reserve(observations.size());
    for(const auto &entry : observations)
    {
        KeyFrame* pKF = entry.first;
        if(!pKF || pKF->isBad())
            continue;

        const int leftIndex = std::get<0>(entry.second);
        const int rightIndex = std::get<1>(entry.second);
        if(leftIndex != -1 && leftIndex < pKF->mLineDescriptors.rows)
            descriptors.push_back(pKF->mLineDescriptors.row(leftIndex));
        if(rightIndex != -1 && rightIndex < pKF->mLineDescriptors.rows)
            descriptors.push_back(pKF->mLineDescriptors.row(rightIndex));
    }

    if(descriptors.empty())
        return;

    const size_t count = descriptors.size();
    std::vector<std::vector<int>> distances(count, std::vector<int>(count, 0));
    for(size_t i = 0; i < count; ++i)
    {
        for(size_t j = i + 1; j < count; ++j)
        {
            const int distance = ORBmatcher::DescriptorDistance(descriptors[i], descriptors[j]);
            distances[i][j] = distance;
            distances[j][i] = distance;
        }
    }

    int bestMedian = INT_MAX;
    size_t bestIdx = 0;
    for(size_t i = 0; i < count; ++i)
    {
        std::vector<int> rowDistances = distances[i];
        std::sort(rowDistances.begin(), rowDistances.end());
        const int median = rowDistances[0.5 * (count - 1)];
        if(median < bestMedian)
        {
            bestMedian = median;
            bestIdx = i;
        }
    }

    std::unique_lock<std::mutex> lock(mMutexFeatures);
    mDescriptor = descriptors[bestIdx].clone();
}

cv::Mat MapLine::GetDescriptor() const
{
    std::unique_lock<std::mutex> lock(mMutexFeatures);
    return mDescriptor.clone();
}

void MapLine::UpdateNormalAndDepth()
{
    std::map<KeyFrame*, std::tuple<int,int>> observations;
    KeyFrame* pRefKF = nullptr;
    Eigen::Vector3f start;
    Eigen::Vector3f end;
    {
        std::unique_lock<std::mutex> lock1(mMutexFeatures);
        std::unique_lock<std::mutex> lock2(mMutexPos);
        if(mbBad)
            return;
        observations = mObservations;
        pRefKF = mpRefKF;
        start = mWorldPosStart;
        end = mWorldPosEnd;
    }

    if(observations.empty() || !pRefKF)
        return;

    const Eigen::Vector3f middle = 0.5f * (start + end);
    Eigen::Vector3f normal = Eigen::Vector3f::Zero();
    int nDirections = 0;
    for(const auto &entry : observations)
    {
        KeyFrame* pKF = entry.first;
        const int leftIndex = std::get<0>(entry.second);
        const int rightIndex = std::get<1>(entry.second);

        if(leftIndex != -1)
        {
            const Eigen::Vector3f cameraCenter = pKF->GetCameraCenter();
            const Eigen::Vector3f direction = middle - cameraCenter;
            if(direction.norm() > 1e-6f)
            {
                normal += direction.normalized();
                ++nDirections;
            }
        }

        if(rightIndex != -1)
        {
            const Eigen::Vector3f cameraCenter = pKF->GetRightCameraCenter();
            const Eigen::Vector3f direction = middle - cameraCenter;
            if(direction.norm() > 1e-6f)
            {
                normal += direction.normalized();
                ++nDirections;
            }
        }
    }

    const Eigen::Vector3f refCenter = pRefKF->GetCameraCenter();
    const float startDist = (start - refCenter).norm();
    const float endDist = (end - refCenter).norm();
    int refLeftIndex = -1;
    int refRightIndex = -1;
    const auto refIt = observations.find(pRefKF);
    if(refIt != observations.end())
    {
        refLeftIndex = std::get<0>(refIt->second);
        refRightIndex = std::get<1>(refIt->second);
    }

    const int scaleLevel = GetKeyFrameLineScaleLevel(pRefKF, refLeftIndex, refRightIndex);
    const float levelScaleFactor = GetScaleFactorAtLevel(pRefKF->mvScaleFactors, scaleLevel);
    const float lastScaleFactor = GetScaleFactorAtLevel(pRefKF->mvScaleFactors, pRefKF->mnScaleLevels - 1);
    const float safeLastScaleFactor = lastScaleFactor > 0.0f ? lastScaleFactor : 1.0f;

    std::unique_lock<std::mutex> lock(mMutexPos);
    mfLength = (start - end).norm();
    mfMaxDistance = std::max(startDist, endDist) * levelScaleFactor;
    mfMinDistance = std::min(startDist, endDist) * levelScaleFactor / safeLastScaleFactor;
    if(nDirections > 0)
    {
        mNormalVector = normal / static_cast<float>(nDirections);
        if(mNormalVector.norm() > 1e-6f)
            mNormalVector.normalize();
    }
}

float MapLine::GetMinDistanceInvariance() const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    return 0.8f * mfMaxDistance;
}

float MapLine::GetMaxDistanceInvariance() const
{
    std::unique_lock<std::mutex> lock(mMutexPos);
    return 1.2f * mfMaxDistance;
}

int MapLine::PredictScale(const float &currentDist, KeyFrame* pKF) const
{
    if(!pKF || currentDist <= 0.0f || !std::isfinite(currentDist) || pKF->mnScaleLevels <= 0 || pKF->mfLogScaleFactor <= 0.0f)
        return 0;

    float ratio = 1.0f;
    {
        std::unique_lock<std::mutex> lock(mMutexPos);
        ratio = mfMaxDistance / currentDist;
    }

    if(ratio <= 0.0f || !std::isfinite(ratio))
        return 0;

    int nScale = static_cast<int>(std::ceil(std::log(ratio) / pKF->mfLogScaleFactor));
    if(nScale < 0)
        nScale = 0;
    else if(nScale >= pKF->mnScaleLevels)
        nScale = pKF->mnScaleLevels - 1;

    return nScale;
}

int MapLine::PredictScale(const float &currentDist, Frame* pF) const
{
    if(!pF || currentDist <= 0.0f || !std::isfinite(currentDist) || pF->mnScaleLevels <= 0 || pF->mfLogScaleFactor <= 0.0f)
        return 0;

    float ratio = 1.0f;
    {
        std::unique_lock<std::mutex> lock(mMutexPos);
        ratio = mfMaxDistance / currentDist;
    }

    if(ratio <= 0.0f || !std::isfinite(ratio))
        return 0;

    int nScale = static_cast<int>(std::ceil(std::log(ratio) / pF->mfLogScaleFactor));
    if(nScale < 0)
        nScale = 0;
    else if(nScale >= pF->mnScaleLevels)
        nScale = pF->mnScaleLevels - 1;

    return nScale;
}

Map* MapLine::GetMap() const
{
    std::unique_lock<std::mutex> lock(mMutexMap);
    return mpMap;
}

void MapLine::UpdateMap(Map* pMap)
{
    std::unique_lock<std::mutex> lock(mMutexMap);
    mpMap = pMap;
}

} // namespace ORB_SLAM3
