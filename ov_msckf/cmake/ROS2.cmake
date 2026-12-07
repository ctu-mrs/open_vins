cmake_minimum_required(VERSION 3.5)

# Find ROS build system
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(ov_core REQUIRED)
find_package(ov_init REQUIRED)
find_package(rclcpp_components REQUIRED)

# Describe ROS project
option(ENABLE_ROS "Enable or disable building with ROS (if it is found)" ON)
if (NOT ENABLE_ROS)
    message(FATAL_ERROR "Build with ROS1.cmake if you don't have ROS.")
endif ()
add_definitions(-DROS_AVAILABLE=2)

# Include our header files
include_directories(
        src
        ${EIGEN3_INCLUDE_DIR}
        ${Boost_INCLUDE_DIRS}
        ${CERES_INCLUDE_DIRS}
)

# Set link libraries used by all binaries
list(APPEND thirdparty_libraries
        ${Boost_LIBRARIES}
        ${CERES_LIBRARIES}
        ${OpenCV_LIBRARIES}
)
list(APPEND ament_libraries
        rclcpp
        tf2_ros
        tf2_geometry_msgs
        std_msgs
        std_srvs
        geometry_msgs
        sensor_msgs
        nav_msgs
        cv_bridge
        image_transport
        ov_core
        ov_init
        rclcpp_components
)

# link targets of the dependencies above (ov_core and ov_init export no targets)
set(ament_link_libraries
        rclcpp::rclcpp
        tf2_ros::tf2_ros
        tf2_geometry_msgs::tf2_geometry_msgs
        ${std_msgs_TARGETS}
        ${std_srvs_TARGETS}
        ${geometry_msgs_TARGETS}
        ${sensor_msgs_TARGETS}
        ${nav_msgs_TARGETS}
        cv_bridge::cv_bridge
        image_transport::image_transport
        ${ov_core_LIBRARIES}
        ${ov_init_LIBRARIES}
        rclcpp_components::component
)
set(ament_include_dirs ${ov_core_INCLUDE_DIRS} ${ov_init_INCLUDE_DIRS})

##################################################
# Make the shared library
##################################################

list(APPEND LIBRARY_SOURCES
        src/dummy.cpp
        src/sim/Simulator.cpp
        src/state/State.cpp
        src/state/StateHelper.cpp
        src/state/Propagator.cpp
        src/core/VioManager.cpp
        src/core/VioManagerHelper.cpp
        src/update/UpdaterHelper.cpp
        src/update/UpdaterMSCKF.cpp
        src/update/UpdaterSLAM.cpp
        src/update/UpdaterZeroVelocity.cpp
)
list(APPEND LIBRARY_SOURCES src/ros/ROS2Visualizer.cpp src/ros/ROSVisualizerHelper.cpp)
file(GLOB_RECURSE LIBRARY_HEADERS "src/*.h")
add_library(ov_msckf_lib SHARED ${LIBRARY_SOURCES} ${LIBRARY_HEADERS})
target_link_libraries(ov_msckf_lib ${ament_link_libraries})
target_include_directories(ov_msckf_lib PUBLIC ${ament_include_dirs})
target_link_libraries(ov_msckf_lib ${thirdparty_libraries})
target_include_directories(ov_msckf_lib PUBLIC src/)
install(TARGETS ov_msckf_lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
        PUBLIC_HEADER DESTINATION include
)
install(DIRECTORY src/
        DESTINATION include
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)
ament_export_include_directories(include)
ament_export_libraries(ov_msckf_lib)

##################################################
# Make binary files!
##################################################

add_executable(run_subscribe_msckf src/run_subscribe_msckf.cpp)
target_link_libraries(run_subscribe_msckf ${ament_link_libraries})
target_include_directories(run_subscribe_msckf PUBLIC ${ament_include_dirs})
target_link_libraries(run_subscribe_msckf ov_msckf_lib ${thirdparty_libraries})
install(TARGETS run_subscribe_msckf DESTINATION lib/${PROJECT_NAME})

add_executable(run_simulation src/run_simulation.cpp)
target_link_libraries(run_simulation ${ament_link_libraries})
target_include_directories(run_simulation PUBLIC ${ament_include_dirs})
target_link_libraries(run_simulation ov_msckf_lib ${thirdparty_libraries})
install(TARGETS run_simulation DESTINATION lib/${PROJECT_NAME})

add_executable(test_sim_meas src/test_sim_meas.cpp)
target_link_libraries(test_sim_meas ${ament_link_libraries})
target_include_directories(test_sim_meas PUBLIC ${ament_include_dirs})
target_link_libraries(test_sim_meas ov_msckf_lib ${thirdparty_libraries})
install(TARGETS test_sim_meas DESTINATION lib/${PROJECT_NAME})

add_executable(test_sim_repeat src/test_sim_repeat.cpp)
target_link_libraries(test_sim_repeat ${ament_link_libraries})
target_include_directories(test_sim_repeat PUBLIC ${ament_include_dirs})
target_link_libraries(test_sim_repeat ov_msckf_lib ${thirdparty_libraries})
install(TARGETS test_sim_repeat DESTINATION lib/${PROJECT_NAME})

add_library(run_subscribe_msckf_composable_component SHARED src/run_subscribe_msckf_component.cpp)
target_link_libraries(run_subscribe_msckf_composable_component ${ament_link_libraries})
target_include_directories(run_subscribe_msckf_composable_component PUBLIC ${ament_include_dirs})
target_link_libraries(run_subscribe_msckf_composable_component ov_msckf_lib ${thirdparty_libraries})
#install(TARGETS run_subscribe_msckf_composable DESTINATION lib/${PROJECT_NAME})

rclcpp_components_register_node(
    run_subscribe_msckf_composable_component
    PLUGIN "msckf_component::SubscribeMSCKF"
    EXECUTABLE run_subscribe_msckf_composable
)

# Install launch and config directories
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch/)
install(DIRECTORY ../config/ DESTINATION share/${PROJECT_NAME}/config/)

install(TARGETS run_subscribe_msckf_composable_component
  EXPORT export_run_subscribe_msckf_composable
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# finally define this as the package
ament_package()
