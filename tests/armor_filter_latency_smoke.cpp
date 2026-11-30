#include "l2_estimation/armor/armor_observation.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
  using namespace L3Estimation;
  namespace VM = VehicleModel;
  const bool snapshot = argc>1 && std::string_view(argv[1])=="--snapshot";
  const auto require = [](bool condition) {
    if (!condition) throw std::runtime_error("滤波状态或协方差验证失败");
  };
  ObsContext context;
  context.name = ArmorName::Infantry3;
  context.camera_matrix = (cv::Mat_<double>(3,3) << 900,0,640,0,910,480,0,0,1);
  context.distortion_coefficients = (cv::Mat_<double>(1,5) << -0.12,0.025,0.001,-0.002,0.003);
  context.camera_in_world.linear() << 0,0,1,-1,0,0,0,-1,0;
  VehicleFilter::MatrixX1 truth = VehicleFilter::MatrixX1::Zero();
  truth[VM::idx::CX] = 4;
  truth[VM::idx::CY] = 0.2;
  truth[VM::idx::CZ] = 0.15;
  truth[VM::idx::ROT_Z] = 0.3;
  truth[VM::idx::LOG_R1] = std::log(0.25);
  truth[VM::idx::LOG_R2] = std::log(0.28);
  const auto inject = [](const auto& delta, auto& state) { VM::injectState(delta,state); };
  const auto minus = [](const auto& nominal, const auto& state, auto& delta) {
    VM::boxMinusState(nominal,state,delta);
  };
  std::cout << std::setprecision(17);
  for (int light_count : {1,2,4}) {
    std::vector<VehicleObs> observations;
    for (int i=0; i<light_count; ++i) {
      const auto points = context.project(i/2,i%2==0,truth);
      observations.push_back(makeLightObs(context,points.first,points.second,i/2,i%2==0,0.8,0.4));
    }
    DepthDiffVector depth;
    DepthDiffMeasure{context.light(0,true)}(truth.data(),depth.data());
    observations.push_back(makeDepthObs(context,0,depth[0],0.01));
    for (int iterations : {1,3,5}) {
      std::vector<double> timings;
      for (int sample=0; sample<(snapshot ? 1 : 160); ++sample) {
        VehicleFilter filter(VM::Motion{},[] { return VehicleFilter::MatrixXX::Zero().eval(); },
                             inject,minus,VehicleFilter::MatrixXX::Identity()*0.01);
        auto initial = truth;
        initial[VM::idx::CX] += 0.04;
        initial[VM::idx::CY] -= 0.015;
        initial[VM::idx::ROT_Z] += 0.02;
        filter.setState(initial);
        filter.setIterationNum(iterations);
        Eigen::VectorXd innovation;
        Eigen::MatrixXd covariance;
        filter.innovation(*observations.front(),innovation,covariance);
        const auto start = std::chrono::steady_clock::now();
        filter.updateMulti(observations);
        const double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        require(filter.state().allFinite() && filter.covariance().allFinite());
        require((filter.state()-truth).norm()<(initial-truth).norm());
        require((filter.covariance()-filter.covariance().transpose()).norm()<1e-10);
        require(filter.covariance().llt().info()==Eigen::Success);
        require((filter.lastResidual().head(4)-innovation).norm()<1e-12);
        require((filter.lastInnovCov().topLeftCorner(4,4)-covariance).norm()<1e-9);
        const auto state = filter.state();
        filter.updateMulti({});
        require((filter.state()-state).norm()==0);
        if (sample>=20) timings.push_back(us);
        if (snapshot) {
          std::cout << light_count << ' ' << iterations << '\n' << filter.state() << '\n'
                    << filter.covariance() << '\n' << filter.lastResidual() << '\n'
                    << filter.lastInnovCov() << '\n';
        }
      }
      if (!snapshot) {
        std::sort(timings.begin(),timings.end());
        std::cout << "PASS lights=" << light_count << " iterations=" << iterations
                  << " median_us=" << timings[timings.size()/2]
                  << " p95_us=" << timings[timings.size()*95/100] << '\n';
      }
    }
  }
}
