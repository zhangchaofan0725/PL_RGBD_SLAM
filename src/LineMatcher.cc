/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gomez Rodriguez, Jose M.M. Montiel and Juan D. Tardos, University of Zaragoza.
* Copyright (C) 2014-2016 Raul Mur-Artal, Jose M.M. Montiel and Juan D. Tardos, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*/

#include "LineMatcher.h"

#include "Frame.h"
#include "GeometricCamera.h"
#include "KeyFrame.h"
#include "MapLine.h"
#include "ORBmatcher.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace ORB_SLAM3
{

namespace
{

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDirectThetaWindow = 0.40f;
constexpr float kDirectDWindow = 120.0f;
constexpr float kProjectionThetaWindow = 0.35f;
constexpr float kProjectionThetaWindowLarge = 0.55f;
constexpr float kProjectionDWindow = 90.0f;
constexpr float kProjectionDWindowLarge = 140.0f;

float PixelDistance(const cv::Point2f &lhs, const cv::Point2f &rhs)
{
    return cv::norm(lhs - rhs);
}

cv::Point2f MidPoint(const cv::Point2f &lhs, const cv::Point2f &rhs)
{
    return cv::Point2f(0.5f * (lhs.x + rhs.x), 0.5f * (lhs.y + rhs.y));
}

float WrapLineAngle(float angle)
{
    while(angle < 0.0f)
        angle += kPi;
    while(angle >= kPi)
        angle -= kPi;
    return angle;
}

float LineAngleDifference(float angle1, float angle2)
{
    float diff = std::fabs(WrapLineAngle(angle1) - WrapLineAngle(angle2));
    if(diff > kPi * 0.5f)
        diff = kPi - diff;
    return diff;
}

float SegmentEndpointError(const cv::Point2f &obsStart,
                           const cv::Point2f &obsEnd,
                           const cv::Point2f &projStart,
                           const cv::Point2f &projEnd)
{
    const float direct = 0.5f * (PixelDistance(obsStart, projStart) + PixelDistance(obsEnd, projEnd));
    const float swapped = 0.5f * (PixelDistance(obsStart, projEnd) + PixelDistance(obsEnd, projStart));
    return std::min(direct, swapped);
}

bool IsObservedLineCompatible(const cv::line_descriptor_c::KeyLine &observed,
                              const LineProjection& projection,
                              bool bLargerSearch)
{
    const cv::Point2f obsStart(observed.startPointX, observed.startPointY);
    const cv::Point2f obsEnd(observed.endPointX, observed.endPointY);
    const cv::Point2f projStart(projection.uS, projection.vS);
    const cv::Point2f projEnd(projection.uE, projection.vE);

    const float obsLength = PixelDistance(obsStart, obsEnd);
    const float projLength = projection.projectedLength;
    if(obsLength < 8.0f || projLength < 8.0f)
        return false;

    const float angleObs = std::atan2(obsEnd.y - obsStart.y, obsEnd.x - obsStart.x);
    const float angleProj = std::atan2(projEnd.y - projStart.y, projEnd.x - projStart.x);
    const float angleDiff = LineAngleDifference(angleObs, angleProj);
    const float endpointError = SegmentEndpointError(obsStart, obsEnd, projStart, projEnd);
    const float midpointError = PixelDistance(MidPoint(obsStart, obsEnd), MidPoint(projStart, projEnd));
    const float lengthRatio = obsLength / std::max(projLength, 1.0f);

    const float maxAngle = bLargerSearch ? 0.55f : 0.35f;
    const float maxEndpointError = bLargerSearch ? 85.0f : 55.0f;
    const float maxMidpointError = bLargerSearch ? 65.0f : 40.0f;
    const float minLengthRatio = bLargerSearch ? 0.20f : 0.35f;
    const float maxLengthRatio = bLargerSearch ? 5.0f : 3.0f;

    return angleDiff <= maxAngle &&
           endpointError <= maxEndpointError &&
           midpointError <= maxMidpointError &&
           lengthRatio >= minLengthRatio &&
           lengthRatio <= maxLengthRatio;
}

bool IsDirectLineCompatible(const cv::line_descriptor_c::KeyLine &lhs,
                            const cv::line_descriptor_c::KeyLine &rhs,
                            bool bRequireMidpointAgreement)
{
    const cv::Point2f lhsStart(lhs.startPointX, lhs.startPointY);
    const cv::Point2f lhsEnd(lhs.endPointX, lhs.endPointY);
    const cv::Point2f rhsStart(rhs.startPointX, rhs.startPointY);
    const cv::Point2f rhsEnd(rhs.endPointX, rhs.endPointY);

    const float lhsLength = PixelDistance(lhsStart, lhsEnd);
    const float rhsLength = PixelDistance(rhsStart, rhsEnd);
    if(lhsLength < 8.0f || rhsLength < 8.0f)
        return false;

    const float angleLhs = std::atan2(lhsEnd.y - lhsStart.y, lhsEnd.x - lhsStart.x);
    const float angleRhs = std::atan2(rhsEnd.y - rhsStart.y, rhsEnd.x - rhsStart.x);
    const float angleDiff = LineAngleDifference(angleLhs, angleRhs);
    if(angleDiff > 0.45f)
        return false;

    const float lengthRatio = lhsLength / std::max(rhsLength, 1.0f);
    if(lengthRatio < 0.30f || lengthRatio > 3.50f)
        return false;

    if(bRequireMidpointAgreement)
    {
        const float midpointError = PixelDistance(MidPoint(lhsStart, lhsEnd), MidPoint(rhsStart, rhsEnd));
        if(midpointError > 90.0f)
            return false;
    }

    return true;
}

int GetFrameLineCount(const Frame& F)
{
    return std::min(F.Nlines,
                    std::min(F.mLineDescriptors.rows, static_cast<int>(F.mvKeyLines.size())));
}

int GetKeyFrameLineCount(const KeyFrame* pKF)
{
    if(!pKF)
        return 0;

    return std::min(pKF->NLines,
                    std::min(pKF->mLineDescriptors.rows, static_cast<int>(pKF->mvKeyLines.size())));
}

template<typename DescriptorAccessor, typename CandidatePredicate>
bool FindBestLineCandidateFromIndices(const cv::Mat &queryDescriptor,
                                      const std::vector<size_t> &candidateIndices,
                                      DescriptorAccessor descriptorAccessor,
                                      CandidatePredicate candidatePredicate,
                                      float nnratio,
                                      int descriptorThreshold,
                                      int &bestIdx)
{
    bestIdx = -1;
    int bestDist = std::numeric_limits<int>::max();
    int secondBestDist = std::numeric_limits<int>::max();

    for(size_t candidate : candidateIndices)
    {
        const int idx = static_cast<int>(candidate);
        if(!candidatePredicate(idx))
            continue;

        const cv::Mat descriptor = descriptorAccessor(idx);
        if(descriptor.empty())
            continue;

        const int dist = LineMatcher::DescriptorDistance(queryDescriptor, descriptor);
        if(dist < bestDist)
        {
            secondBestDist = bestDist;
            bestDist = dist;
            bestIdx = idx;
        }
        else if(dist < secondBestDist)
        {
            secondBestDist = dist;
        }
    }

    if(bestIdx < 0 || bestDist > descriptorThreshold)
        return false;

    if(secondBestDist != std::numeric_limits<int>::max() && bestDist > nnratio * secondBestDist)
        return false;

    return true;
}

template<typename FrameType>
bool ProjectMapLineToEntity(const MapLine* pML, const FrameType& F, LineProjection& projection)
{
    if(!pML)
        return false;

    const FrameTransformsForLineProjection frameTfs(F);
    return projection.ProjectLineWithCheck(pML, F, frameTfs, false);
}

bool ProjectMapLineWithSim3(KeyFrame* pKF, const MapLine* pML, const Sophus::Sim3f& Scw, LineProjection& projection)
{
    static const float kMinDepth = 1e-6f;
    static const float kMinProjectedLength = 8.0f;
    static const float kBorderMargin = 25.0f;

    if(!pKF || !pKF->mpCamera || !pML || pML->isBad())
        return false;

    Eigen::Vector3f startW;
    Eigen::Vector3f endW;
    pML->GetWorldEndpoints(startW, endW);
    projection.p3DMw = 0.5f * (startW + endW);

    const Eigen::Vector3f startC = Scw * startW;
    const Eigen::Vector3f endC = Scw * endW;
    const Eigen::Vector3f middleC = Scw * projection.p3DMw;
    if(startC(2) <= kMinDepth || endC(2) <= kMinDepth || middleC(2) <= kMinDepth)
        return false;

    const Eigen::Vector2f uvM = pKF->mpCamera->project(middleC);
    projection.uM = uvM(0);
    projection.vM = uvM(1);
    if(projection.uM < pKF->mnMinX || projection.uM > pKF->mnMaxX ||
       projection.vM < pKF->mnMinY || projection.vM > pKF->mnMaxY)
        return false;

    projection.distMiddlePoint = middleC.norm();
    if(projection.distMiddlePoint < pML->GetMinDistanceInvariance() ||
       projection.distMiddlePoint > pML->GetMaxDistanceInvariance())
        return false;

    const Eigen::Vector2f uvS = pKF->mpCamera->project(startC);
    const Eigen::Vector2f uvE = pKF->mpCamera->project(endC);
    projection.uS = uvS(0);
    projection.vS = uvS(1);
    projection.uE = uvE(0);
    projection.vE = uvE(1);
    projection.invSz = 1.0f / startC(2);
    projection.invEz = 1.0f / endC(2);
    projection.projectedLength = std::sqrt((projection.uS - projection.uE) * (projection.uS - projection.uE) +
                                           (projection.vS - projection.vE) * (projection.vS - projection.vE));
    if(projection.projectedLength < kMinProjectedLength)
        return false;

    const float minX = pKF->mnMinX - kBorderMargin;
    const float maxX = pKF->mnMaxX + kBorderMargin;
    const float minY = pKF->mnMinY - kBorderMargin;
    const float maxY = pKF->mnMaxY + kBorderMargin;
    if((projection.uS < minX && projection.uE < minX) || (projection.uS > maxX && projection.uE > maxX))
        return false;
    if((projection.vS < minY && projection.vE < minY) || (projection.vS > maxY && projection.vE > maxY))
        return false;

    return GetLine2DRepresentation(projection.uS, projection.vS, projection.uE, projection.vE,
                                   projection.lineRepresentation);
}

float GetProjectionThetaWindow(const bool bLargerSearch, const float scale = 1.0f)
{
    return (bLargerSearch ? kProjectionThetaWindowLarge : kProjectionThetaWindow) * scale;
}

float GetProjectionDWindow(const bool bLargerSearch, const float scale = 1.0f)
{
    return (bLargerSearch ? kProjectionDWindowLarge : kProjectionDWindow) * scale;
}

} // namespace

const int LineMatcher::TH_HIGH = 110;
const int LineMatcher::TH_LOW = 60;

LineMatcher::LineMatcher(float nnratio)
    : mfNNratio(nnratio)
{
}

int LineMatcher::DescriptorDistance(const cv::Mat &a, const cv::Mat &b)
{
    return ORBmatcher::DescriptorDistance(a, b);
}

int LineMatcher::SearchByKnn(KeyFrame* pKF, const Frame &F, std::vector<MapLine*> &vpMapLineMatches) const
{
    vpMapLineMatches.assign(F.Nlines, static_cast<MapLine*>(NULL));
    if(!pKF || GetFrameLineCount(F) <= 0 || pKF->mLineDescriptors.empty())
        return 0;

    const std::vector<MapLine*> vpMapLinesKF = pKF->GetMapLineMatches();
    if(vpMapLinesKF.empty())
        return 0;

    std::unordered_set<MapLine*> seenMapLines;
    int nmatches = 0;

    for(size_t i = 0; i < vpMapLinesKF.size() && i < static_cast<size_t>(GetKeyFrameLineCount(pKF)); ++i)
    {
        MapLine* pML = vpMapLinesKF[i];
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;

        Line2DRepresentation lineRepresentation;
        if(!pKF->GetLineRepresentation(static_cast<int>(i), lineRepresentation))
            continue;

        const std::vector<size_t> candidateIndices = F.GetLineFeaturesInArea(lineRepresentation, kDirectThetaWindow, kDirectDWindow);
        if(candidateIndices.empty())
            continue;

        const cv::Mat queryDescriptor = pKF->mLineDescriptors.row(static_cast<int>(i));
        pML->IncreaseVisible();

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            queryDescriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return F.mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                if(vpMapLineMatches[idx])
                    return false;
                return IsDirectLineCompatible(pKF->mvKeyLines[i], F.mvKeyLines[idx], false);
            },
            mfNNratio,
            TH_LOW,
            bestIdx);

        if(!found)
            continue;

        vpMapLineMatches[bestIdx] = pML;
        ++nmatches;
    }

    return nmatches;
}

int LineMatcher::SearchByKnn(Frame &CurrentFrame, const Frame &LastFrame) const
{
    if(GetFrameLineCount(CurrentFrame) <= 0 || GetFrameLineCount(LastFrame) <= 0)
        return 0;

    std::unordered_set<MapLine*> seenMapLines;
    int nmatches = 0;

    for(int i = 0; i < GetFrameLineCount(LastFrame); ++i)
    {
        MapLine* pML = LastFrame.mvpMapLines[i];
        if(!pML || pML->isBad())
            continue;
        if(LastFrame.mvbLineOutlier.size() > static_cast<size_t>(i) && LastFrame.mvbLineOutlier[i])
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;

        Line2DRepresentation lineRepresentation;
        if(!LastFrame.GetLineRepresentation(i, lineRepresentation))
            continue;

        const std::vector<size_t> candidateIndices = CurrentFrame.GetLineFeaturesInArea(lineRepresentation, kDirectThetaWindow, kDirectDWindow);
        if(candidateIndices.empty())
            continue;

        const cv::Mat queryDescriptor = LastFrame.mLineDescriptors.row(i);
        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            queryDescriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return CurrentFrame.mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                if(CurrentFrame.mvpMapLines[idx])
                    return false;
                if(CurrentFrame.mvbLineOutlier.size() > static_cast<size_t>(idx) && CurrentFrame.mvbLineOutlier[idx])
                    return false;
                return IsDirectLineCompatible(LastFrame.mvKeyLines[i], CurrentFrame.mvKeyLines[idx], true);
            },
            mfNNratio,
            TH_LOW,
            bestIdx);

        if(!found)
            continue;

        CurrentFrame.mvpMapLines[bestIdx] = pML;
        if(CurrentFrame.mvbLineOutlier.size() > static_cast<size_t>(bestIdx))
            CurrentFrame.mvbLineOutlier[bestIdx] = false;
        pML->mnLastFrameSeen = CurrentFrame.mnId;
        ++nmatches;
    }

    return nmatches;
}

int LineMatcher::SearchByKnn(Frame &F, const std::vector<MapLine*> &vpMapLines) const
{
    return SearchByProjection(F, vpMapLines, true);
}

int LineMatcher::SearchByProjection(Frame &F, const std::vector<MapLine*> &vpMapLines, bool bLargerSearch) const
{
    if(GetFrameLineCount(F) <= 0 || vpMapLines.empty())
        return 0;

    int nmatches = 0;
    std::unordered_set<MapLine*> seenMapLines;
    for(MapLine* pML : vpMapLines)
    {
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;
        if(pML->mnLastFrameSeen == F.mnId)
            continue;

        const cv::Mat descriptor = pML->GetDescriptor();
        if(descriptor.empty())
            continue;

        LineProjection projection;
        if(!ProjectMapLineToEntity(pML, F, projection))
            continue;

        const std::vector<size_t> candidateIndices =
            F.GetLineFeaturesInArea(projection.lineRepresentation,
                                    GetProjectionThetaWindow(bLargerSearch),
                                    GetProjectionDWindow(bLargerSearch));
        if(candidateIndices.empty())
            continue;

        pML->IncreaseVisible();

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            descriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return F.mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                if(F.mvpMapLines[idx])
                    return false;
                if(F.mvbLineOutlier.size() > static_cast<size_t>(idx) && F.mvbLineOutlier[idx])
                    return false;
                return IsObservedLineCompatible(F.mvKeyLines[idx], projection, bLargerSearch);
            },
            mfNNratio,
            TH_HIGH,
            bestIdx);

        if(!found)
            continue;

        F.mvpMapLines[bestIdx] = pML;
        if(F.mvbLineOutlier.size() > static_cast<size_t>(bestIdx))
            F.mvbLineOutlier[bestIdx] = false;
        pML->mnLastFrameSeen = F.mnId;
        ++nmatches;
    }

    return nmatches;
}

int LineMatcher::SearchByProjection(Frame &CurrentFrame, KeyFrame* pKF, const std::set<MapLine*> &sAlreadyFound,
                                    bool bLargerSearch, const int &descriptorDist) const
{
    if(!pKF || GetFrameLineCount(CurrentFrame) <= 0)
        return 0;

    const std::vector<MapLine*> vpMapLinesKF = pKF->GetMapLineMatches();
    if(vpMapLinesKF.empty())
        return 0;

    std::unordered_set<MapLine*> seenMapLines;
    int nmatches = 0;
    for(MapLine* pML : vpMapLinesKF)
    {
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;
        if(sAlreadyFound.find(pML) != sAlreadyFound.end())
            continue;

        const cv::Mat descriptor = pML->GetDescriptor();
        if(descriptor.empty())
            continue;

        LineProjection projection;
        if(!ProjectMapLineToEntity(pML, CurrentFrame, projection))
            continue;

        const std::vector<size_t> candidateIndices =
            CurrentFrame.GetLineFeaturesInArea(projection.lineRepresentation,
                                               GetProjectionThetaWindow(bLargerSearch),
                                               GetProjectionDWindow(bLargerSearch));
        if(candidateIndices.empty())
            continue;

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            descriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return CurrentFrame.mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                if(CurrentFrame.mvpMapLines[idx])
                    return false;
                if(CurrentFrame.mvbLineOutlier.size() > static_cast<size_t>(idx) && CurrentFrame.mvbLineOutlier[idx])
                    return false;
                return IsObservedLineCompatible(CurrentFrame.mvKeyLines[idx], projection, bLargerSearch);
            },
            mfNNratio,
            descriptorDist,
            bestIdx);

        if(!found)
            continue;

        CurrentFrame.mvpMapLines[bestIdx] = pML;
        if(CurrentFrame.mvbLineOutlier.size() > static_cast<size_t>(bestIdx))
            CurrentFrame.mvbLineOutlier[bestIdx] = false;
        pML->mnLastFrameSeen = CurrentFrame.mnId;
        ++nmatches;
    }

    return nmatches;
}

int LineMatcher::SearchByProjection(KeyFrame* pKF, const Sophus::Sim3f& Scw,
                                    const std::vector<MapLine*> &vpLines,
                                    std::vector<MapLine*> &vpMatched, int th, float ratioHamming) const
{
    if(!pKF || GetKeyFrameLineCount(pKF) <= 0 || vpLines.empty())
        return 0;

    vpMatched.assign(pKF->NLines, static_cast<MapLine*>(NULL));
    const float scale = std::max(1.0f, th / 3.0f);
    const float dtheta = std::min(GetProjectionThetaWindow(false, scale), 0.75f);
    const float dd = GetProjectionDWindow(false, scale);
    const float nnratio = ratioHamming > 0.0f ? ratioHamming : mfNNratio;

    std::unordered_set<MapLine*> seenMapLines;
    int nmatches = 0;
    for(MapLine* pML : vpLines)
    {
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;

        const cv::Mat descriptor = pML->GetDescriptor();
        if(descriptor.empty())
            continue;

        LineProjection projection;
        if(!ProjectMapLineWithSim3(pKF, pML, Scw, projection))
            continue;

        const std::vector<size_t> candidateIndices = pKF->GetLineFeaturesInArea(projection.lineRepresentation, dtheta, dd);
        if(candidateIndices.empty())
            continue;

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            descriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return pKF->mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                return IsObservedLineCompatible(pKF->mvKeyLines[idx], projection, scale > 1.5f) && !vpMatched[idx];
            },
            nnratio,
            TH_HIGH,
            bestIdx);

        if(!found)
            continue;

        vpMatched[bestIdx] = pML;
        ++nmatches;
    }

    return nmatches;
}

int LineMatcher::SearchByProjection(KeyFrame* pKF, const Sophus::Sim3f& Scw,
                                    const std::vector<MapLine*> &vpLines,
                                    const std::vector<KeyFrame*> &vpLinesKFs,
                                    std::vector<MapLine*> &vpMatched,
                                    std::vector<KeyFrame*> &vpMatchedKF,
                                    int th, float ratioHamming) const
{
    if(!pKF || GetKeyFrameLineCount(pKF) <= 0 || vpLines.empty())
        return 0;

    vpMatched.assign(pKF->NLines, static_cast<MapLine*>(NULL));
    vpMatchedKF.assign(pKF->NLines, static_cast<KeyFrame*>(NULL));
    const float scale = std::max(1.0f, th / 3.0f);
    const float dtheta = std::min(GetProjectionThetaWindow(false, scale), 0.75f);
    const float dd = GetProjectionDWindow(false, scale);
    const float nnratio = ratioHamming > 0.0f ? ratioHamming : mfNNratio;

    std::unordered_set<MapLine*> seenMapLines;
    int nmatches = 0;
    for(size_t i = 0; i < vpLines.size(); ++i)
    {
        MapLine* pML = vpLines[i];
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;

        const cv::Mat descriptor = pML->GetDescriptor();
        if(descriptor.empty())
            continue;

        LineProjection projection;
        if(!ProjectMapLineWithSim3(pKF, pML, Scw, projection))
            continue;

        const std::vector<size_t> candidateIndices = pKF->GetLineFeaturesInArea(projection.lineRepresentation, dtheta, dd);
        if(candidateIndices.empty())
            continue;

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            descriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return pKF->mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                return IsObservedLineCompatible(pKF->mvKeyLines[idx], projection, scale > 1.5f) && !vpMatched[idx];
            },
            nnratio,
            TH_HIGH,
            bestIdx);

        if(!found)
            continue;

        vpMatched[bestIdx] = pML;
        vpMatchedKF[bestIdx] = i < vpLinesKFs.size() ? vpLinesKFs[i] : static_cast<KeyFrame*>(NULL);
        ++nmatches;
    }

    return nmatches;
}

int LineMatcher::Fuse(KeyFrame* pKF, const std::vector<MapLine*> &vpMapLines, bool bLargerSearch) const
{
    if(!pKF || GetKeyFrameLineCount(pKF) <= 0 || vpMapLines.empty())
        return 0;

    std::unordered_set<MapLine*> seenMapLines;
    int nfused = 0;
    for(MapLine* pML : vpMapLines)
    {
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;
        if(pML->IsInKeyFrame(pKF))
            continue;

        const cv::Mat descriptor = pML->GetDescriptor();
        if(descriptor.empty())
            continue;

        LineProjection projection;
        if(!ProjectMapLineToEntity(pML, *pKF, projection))
            continue;

        const std::vector<size_t> candidateIndices =
            pKF->GetLineFeaturesInArea(projection.lineRepresentation,
                                       GetProjectionThetaWindow(bLargerSearch),
                                       GetProjectionDWindow(bLargerSearch));
        if(candidateIndices.empty())
            continue;

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            descriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return pKF->mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                return IsObservedLineCompatible(pKF->mvKeyLines[idx], projection, bLargerSearch);
            },
            mfNNratio,
            TH_HIGH,
            bestIdx);

        if(!found)
            continue;

        MapLine* pExisting = pKF->GetMapLine(bestIdx);
        if(!pExisting || pExisting->isBad())
        {
            pKF->AddMapLine(pML, bestIdx);
            pML->AddObservation(pKF, bestIdx);
            ++nfused;
            continue;
        }

        if(pExisting == pML)
            continue;

        if(pExisting->Observations() >= pML->Observations())
            pML->Replace(pExisting);
        else
            pExisting->Replace(pML);
        ++nfused;
    }

    return nfused;
}

int LineMatcher::Fuse(KeyFrame* pKF, const Sophus::Sim3f& Scw, const std::vector<MapLine*> &vpLines,
                      const float th, std::vector<MapLine*> &vpReplaceLine) const
{
    if(!pKF || GetKeyFrameLineCount(pKF) <= 0 || vpLines.empty())
        return 0;

    vpReplaceLine.assign(vpLines.size(), static_cast<MapLine*>(NULL));
    const float scale = std::max(1.0f, th / 3.0f);
    const float dtheta = std::min(GetProjectionThetaWindow(false, scale), 0.75f);
    const float dd = GetProjectionDWindow(false, scale);

    std::unordered_set<MapLine*> seenMapLines;
    int nfused = 0;
    for(size_t i = 0; i < vpLines.size(); ++i)
    {
        MapLine* pML = vpLines[i];
        if(!pML || pML->isBad())
            continue;
        if(!seenMapLines.insert(pML).second)
            continue;

        const cv::Mat descriptor = pML->GetDescriptor();
        if(descriptor.empty())
            continue;

        LineProjection projection;
        if(!ProjectMapLineWithSim3(pKF, pML, Scw, projection))
            continue;

        const std::vector<size_t> candidateIndices = pKF->GetLineFeaturesInArea(projection.lineRepresentation, dtheta, dd);
        if(candidateIndices.empty())
            continue;

        int bestIdx = -1;
        const bool found = FindBestLineCandidateFromIndices(
            descriptor,
            candidateIndices,
            [&](int idx) -> cv::Mat { return pKF->mLineDescriptors.row(idx); },
            [&](int idx) -> bool {
                return IsObservedLineCompatible(pKF->mvKeyLines[idx], projection, scale > 1.5f);
            },
            mfNNratio,
            TH_HIGH,
            bestIdx);

        if(!found)
            continue;

        MapLine* pExisting = pKF->GetMapLine(bestIdx);
        if(!pExisting || pExisting->isBad())
        {
            pKF->AddMapLine(pML, bestIdx);
            pML->AddObservation(pKF, bestIdx);
            ++nfused;
            continue;
        }

        if(pExisting == pML)
            continue;

        vpReplaceLine[i] = pExisting;
        ++nfused;
    }

    return nfused;
}

bool LineMatcher::IsProjectionConsistent(const Frame &F, int lineIdx, const MapLine* pML, bool bLargerSearch) const
{
    if(!pML || pML->isBad() || lineIdx < 0 || lineIdx >= GetFrameLineCount(F))
        return false;

    LineProjection projection;
    if(!ProjectMapLineToEntity(pML, F, projection))
        return false;

    return IsObservedLineCompatible(F.mvKeyLines[lineIdx], projection, bLargerSearch);
}

} // namespace ORB_SLAM3
