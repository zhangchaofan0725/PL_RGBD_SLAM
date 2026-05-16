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

#ifndef LINEMATCHER_H
#define LINEMATCHER_H

#include <set>
#include <vector>

#include <opencv2/core/core.hpp>
#include <sophus/sim3.hpp>

#include "LineProjection.h"

namespace ORB_SLAM3
{

class Frame;
class KeyFrame;
class MapLine;

class LineMatcher
{
public:
    static const int TH_HIGH;
    static const int TH_LOW;

    explicit LineMatcher(float nnratio = 0.8f);

    static int DescriptorDistance(const cv::Mat &a, const cv::Mat &b);

    int SearchByKnn(KeyFrame* pKF, const Frame &F, std::vector<MapLine*> &vpMapLineMatches) const;
    int SearchByKnn(Frame &CurrentFrame, const Frame &LastFrame) const;
    int SearchByKnn(Frame &F, const std::vector<MapLine*> &vpMapLines) const;

    int SearchByProjection(Frame &F, const std::vector<MapLine*> &vpMapLines, bool bLargerSearch = false) const;
    int SearchByProjection(Frame &CurrentFrame, KeyFrame* pKF, const std::set<MapLine*> &sAlreadyFound,
                           bool bLargerSearch, const int &descriptorDist = TH_HIGH) const;
    int SearchByProjection(KeyFrame* pKF, const Sophus::Sim3f& Scw, const std::vector<MapLine*> &vpLines,
                           std::vector<MapLine*> &vpMatched, int th, float ratioHamming = 1.0f) const;
    int SearchByProjection(KeyFrame* pKF, const Sophus::Sim3f& Scw, const std::vector<MapLine*> &vpLines,
                           const std::vector<KeyFrame*> &vpLinesKFs, std::vector<MapLine*> &vpMatched,
                           std::vector<KeyFrame*> &vpMatchedKF, int th, float ratioHamming = 1.0f) const;

    int Fuse(KeyFrame* pKF, const std::vector<MapLine*> &vpMapLines, bool bLargerSearch = false) const;
    int Fuse(KeyFrame* pKF, const Sophus::Sim3f& Scw, const std::vector<MapLine*> &vpLines,
             const float th, std::vector<MapLine*> &vpReplaceLine) const;

    bool IsProjectionConsistent(const Frame &F, int lineIdx, const MapLine* pML, bool bLargerSearch = false) const;

private:
    float mfNNratio;
};

} // namespace ORB_SLAM3

#endif // LINEMATCHER_H
