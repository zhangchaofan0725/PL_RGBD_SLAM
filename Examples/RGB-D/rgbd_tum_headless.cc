#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "System.h"
#include "Tracking.h"

namespace {

struct SequenceData
{
    std::vector<std::string> rgbFiles;
    std::vector<std::string> depthFiles;
    std::vector<double> timestamps;
};

bool LoadImages(const std::string& associationFile, SequenceData& sequence)
{
    std::ifstream input(associationFile.c_str());
    if(!input.is_open())
    {
        std::cerr << "Failed to open association file: " << associationFile << std::endl;
        return false;
    }

    std::string line;
    while(std::getline(input, line))
    {
        if(line.empty())
            continue;

        std::stringstream ss(line);
        double tRgb = 0.0;
        double tDepth = 0.0;
        std::string rgbPath;
        std::string depthPath;
        ss >> tRgb >> rgbPath >> tDepth >> depthPath;
        if(rgbPath.empty() || depthPath.empty())
            continue;

        sequence.timestamps.push_back(tRgb);
        sequence.rgbFiles.push_back(rgbPath);
        sequence.depthFiles.push_back(depthPath);
    }

    return !sequence.rgbFiles.empty();
}

const char* TrackingStateToString(const int state)
{
    switch(state)
    {
        case ORB_SLAM3::Tracking::NO_IMAGES_YET:
            return "NO_IMAGES_YET";
        case ORB_SLAM3::Tracking::NOT_INITIALIZED:
            return "NOT_INITIALIZED";
        case ORB_SLAM3::Tracking::OK:
            return "OK";
        case ORB_SLAM3::Tracking::RECENTLY_LOST:
            return "RECENTLY_LOST";
        case ORB_SLAM3::Tracking::LOST:
            return "LOST";
        case ORB_SLAM3::Tracking::OK_KLT:
            return "OK_KLT";
        default:
            return "UNKNOWN";
    }
}

bool UseTimestampSleep(const std::string& mode)
{
    return mode == "timestamp" || mode == "realtime";
}

} // namespace

int main(int argc, char** argv)
{
    if(argc != 7 && argc != 9)
    {
        std::cerr << "Usage: ./rgbd_tum_headless path_to_vocabulary path_to_settings "
                  << "path_to_sequence path_to_association camera_trajectory keyframe_trajectory "
                  << "[sleep_mode(none|timestamp)] [post_wait_ms]" << std::endl;
        return 1;
    }

    const std::string vocabularyPath = argv[1];
    const std::string settingsPath = argv[2];
    const std::string sequencePath = argv[3];
    const std::string associationPath = argv[4];
    const std::string cameraTrajectoryPath = argv[5];
    const std::string keyframeTrajectoryPath = argv[6];
    const std::string sleepMode = (argc >= 8) ? argv[7] : "none";
    const int postWaitMs = (argc == 9) ? std::max(0, std::atoi(argv[8])) : 0;

    SequenceData sequence;
    if(!LoadImages(associationPath, sequence))
    {
        std::cerr << "No valid frames loaded from association file: " << associationPath << std::endl;
        return 2;
    }

    ORB_SLAM3::System slam(vocabularyPath, settingsPath, ORB_SLAM3::System::RGBD, false);
    const float imageScale = slam.GetImageScale();
    const bool useTimestampSleep = UseTimestampSleep(sleepMode);

    std::vector<float> trackingTimes(sequence.rgbFiles.size(), 0.0f);
    int okFrames = 0;
    int recentlyLostFrames = 0;
    int lostFrames = 0;
    int finalTrackingState = ORB_SLAM3::Tracking::NO_IMAGES_YET;

    const std::chrono::steady_clock::time_point wallStart = std::chrono::steady_clock::now();

    for(size_t i = 0; i < sequence.rgbFiles.size(); ++i)
    {
        cv::Mat rgb = cv::imread(sequencePath + "/" + sequence.rgbFiles[i], cv::IMREAD_UNCHANGED);
        cv::Mat depth = cv::imread(sequencePath + "/" + sequence.depthFiles[i], cv::IMREAD_UNCHANGED);
        const double timestamp = sequence.timestamps[i];

        if(rgb.empty())
        {
            std::cerr << "Failed to load RGB image: " << sequencePath << "/" << sequence.rgbFiles[i] << std::endl;
            return 3;
        }

        if(depth.empty())
        {
            std::cerr << "Failed to load depth image: " << sequencePath << "/" << sequence.depthFiles[i] << std::endl;
            return 4;
        }

        if(imageScale != 1.f)
        {
            const int width = rgb.cols * imageScale;
            const int height = rgb.rows * imageScale;
            cv::resize(rgb, rgb, cv::Size(width, height));
            cv::resize(depth, depth, cv::Size(width, height));
        }

        const std::chrono::steady_clock::time_point trackStart = std::chrono::steady_clock::now();
        slam.TrackRGBD(rgb, depth, timestamp);
        const std::chrono::steady_clock::time_point trackEnd = std::chrono::steady_clock::now();

        const double trackTime = std::chrono::duration_cast<std::chrono::duration<double> >(trackEnd - trackStart).count();
        trackingTimes[i] = static_cast<float>(trackTime);

        finalTrackingState = slam.GetTrackingState();
        if(finalTrackingState == ORB_SLAM3::Tracking::OK || finalTrackingState == ORB_SLAM3::Tracking::OK_KLT)
            ++okFrames;
        else if(finalTrackingState == ORB_SLAM3::Tracking::RECENTLY_LOST)
            ++recentlyLostFrames;
        else if(finalTrackingState == ORB_SLAM3::Tracking::LOST)
            ++lostFrames;

        if(useTimestampSleep)
        {
            double frameInterval = 0.0;
            if(i + 1 < sequence.timestamps.size())
                frameInterval = sequence.timestamps[i + 1] - timestamp;
            else if(i > 0)
                frameInterval = timestamp - sequence.timestamps[i - 1];

            if(trackTime < frameInterval)
                usleep((frameInterval - trackTime) * 1e6);
        }
    }

    if(postWaitMs > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(postWaitMs));

    slam.Shutdown();
    if(okFrames > 0)
    {
        slam.SaveTrajectoryTUM(cameraTrajectoryPath);
        slam.SaveKeyFrameTrajectoryTUM(keyframeTrajectoryPath);
    }
    else
    {
        std::ofstream(cameraTrajectoryPath.c_str()).close();
        std::ofstream(keyframeTrajectoryPath.c_str()).close();
        std::cout << "[HEADLESS_TRAJECTORY] skipped=1 reason=no_ok_frames" << std::endl;
    }

    std::sort(trackingTimes.begin(), trackingTimes.end());
    float totalTrackingTime = 0.0f;
    for(size_t i = 0; i < trackingTimes.size(); ++i)
        totalTrackingTime += trackingTimes[i];

    const double wallSeconds = std::chrono::duration_cast<std::chrono::duration<double> >(
        std::chrono::steady_clock::now() - wallStart).count();

    std::cout << "[HEADLESS_SUMMARY] processed_frames=" << sequence.rgbFiles.size()
              << " ok_frames=" << okFrames
              << " recently_lost_frames=" << recentlyLostFrames
              << " lost_frames=" << lostFrames
              << " final_state=" << TrackingStateToString(finalTrackingState)
              << " median_track_s=" << trackingTimes[trackingTimes.size() / 2]
              << " mean_track_s=" << (totalTrackingTime / trackingTimes.size())
              << " wall_s=" << wallSeconds
              << " sleep_mode=" << sleepMode
              << " post_wait_ms=" << postWaitMs
              << std::endl;

    return 0;
}
