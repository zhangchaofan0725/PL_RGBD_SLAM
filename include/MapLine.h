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

#ifndef MAPLINE_H
#define MAPLINE_H

#include <Eigen/Core>

#include <map>
#include <mutex>
#include <tuple>

#include <opencv2/core.hpp>

namespace ORB_SLAM3
{

class Frame;
class KeyFrame;
class Map;

class MapLine
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    MapLine();
    MapLine(const Eigen::Vector3f &startPos, const Eigen::Vector3f &endPos, KeyFrame* pRefKF, Map* pMap);
    MapLine(const Eigen::Vector3f &startPos, const Eigen::Vector3f &endPos, Map* pMap, Frame* pFrame, const int &idxF);

    void SetWorldEndpoints(const Eigen::Vector3f &startPos, const Eigen::Vector3f &endPos);
    void GetWorldEndpoints(Eigen::Vector3f &startPos, Eigen::Vector3f &endPos) const;
    Eigen::Vector3f GetWorldPosStart() const;
    Eigen::Vector3f GetWorldPosEnd() const;
    Eigen::Vector3f GetNormal() const;
    float GetLength() const;

    KeyFrame* GetReferenceKeyFrame() const;
    std::map<KeyFrame*, std::tuple<int,int>> GetObservations() const;
    int Observations() const;

    void AddObservation(KeyFrame* pKF, int idx);
    void EraseObservation(KeyFrame* pKF);
    std::tuple<int,int> GetIndexInKeyFrame(KeyFrame* pKF) const;
    bool IsInKeyFrame(KeyFrame* pKF) const;

    void SetBadFlag();
    bool isBad() const;
    void Replace(MapLine* pML);
    MapLine* GetReplaced() const;

    void IncreaseVisible(int n = 1);
    void IncreaseFound(int n = 1);
    float GetFoundRatio() const;
    float GetMinDistanceInvariance() const;
    float GetMaxDistanceInvariance() const;
    inline int GetFound() const
    {
        return mnFound;
    }

    void ComputeDistinctiveDescriptors();
    cv::Mat GetDescriptor() const;
    void UpdateNormalAndDepth();
    int PredictScale(const float &currentDist, KeyFrame* pKF) const;
    int PredictScale(const float &currentDist, Frame* pF) const;

    Map* GetMap() const;
    void UpdateMap(Map* pMap);

    static long unsigned int nNextId;
    static std::mutex mGlobalMutex;
    long unsigned int mnId;
    long int mnFirstKFid;
    long int mnFirstFrame;
    int nObs;

    long unsigned int mnTrackReferenceForFrame;
    long unsigned int mnLastFrameSeen;
    long unsigned int mnBALocalForKF;
    long unsigned int mnFuseCandidateForKF;
    unsigned int mnOriginMapId;

private:
    mutable std::mutex mMutexPos;
    mutable std::mutex mMutexFeatures;
    mutable std::mutex mMutexMap;

    Eigen::Vector3f mWorldPosStart;
    Eigen::Vector3f mWorldPosEnd;
    Eigen::Vector3f mNormalVector;
    float mfLength;

    std::map<KeyFrame*, std::tuple<int,int>> mObservations;
    cv::Mat mDescriptor;
    KeyFrame* mpRefKF;
    int mnVisible;
    int mnFound;
    Map* mpMap;
    bool mbBad;
    MapLine* mpReplaced;
    float mfMinDistance;
    float mfMaxDistance;
};

} // namespace ORB_SLAM3

#endif // MAPLINE_H
