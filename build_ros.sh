echo "Building PL_RGBD_SLAM ROS nodes"

if [ ! -d Examples/ROS/ORB_SLAM3 ]; then
  echo "ROS examples are not included in this PL_RGBD_SLAM baseline." >&2
  exit 1
fi

cd Examples/ROS/ORB_SLAM3
mkdir build
cd build
cmake .. -DROS_BUILD_TYPE=Release
make -j
