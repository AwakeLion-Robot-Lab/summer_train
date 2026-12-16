#include "l2_estimation/armor/armor_observation.hpp"
#include "l2_estimation/armor/armor_matcher.hpp"
#include "l4_control/fire_decision.hpp"
#include "l3_planning/predictor.hpp"
#include "l3_planning/in_plate_aim.hpp"
#include "runtime/l4_target_adapter.hpp"

#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
}

int main() {
  using namespace L3Estimation;
  namespace VM = VehicleModel;
  EskfTarget::State state = EskfTarget::State::Zero();
  state[VM::idx::CX] = 4;
  state[VM::idx::CZ] = 0.2;
  state[VM::idx::LOG_R1] = std::log(0.25);
  state[VM::idx::LOG_R2] = std::log(0.3);
  state[VM::idx::HEIGHT] = 0.06;
  state[VM::idx::HEIGHT2] = -0.04;
  state[VM::idx::HEIGHT3] = 0.11;
  const std::array<double,4> heights{0,0.06,-0.04,0.11};
  for (int id=0; id<4; ++id) {
    const auto pose = VM::armorPose<double>(state.data(),id,4,ArmorName::Infantry3);
    require(std::abs(pose.translation().z()-0.2-heights[id])<1e-12,
            "每块装甲板必须使用自己的高度");
  }
  state[VM::idx::ROT_X] = 0.06;
  state[VM::idx::ROT_Y] = -0.04;
  state[VM::idx::ROT_Z] = 0.25;
  const Eigen::Vector3d center(4,0,0.2);
  const auto rotation = VM::vehicleRotation<double>(state.data(),ArmorName::Infantry3);
  for (int id=0; id<4; ++id) {
    const double angle = id*std::numbers::pi/2;
    const double radius = id%2 ? 0.3 : 0.25;
    const Eigen::Vector3d expected = center + rotation * Eigen::Vector3d(
      -radius*std::cos(angle),-radius*std::sin(angle),heights[id]);
    require((VM::armorPose<double>(state.data(),id,4,ArmorName::Infantry3).translation()-expected).norm()<1e-12,
            "倾斜车体的安装高度变换错误");
  }
  const auto noise = VM::processNoise(state,0.01,ArmorName::Infantry3,{});
  require(noise(VM::idx::HEIGHT2,VM::idx::HEIGHT2)>0 && noise(VM::idx::HEIGHT3,VM::idx::HEIGHT3)>0,
          "独立高度缺少过程噪声");
  auto clamped = state;
  clamped[VM::idx::HEIGHT2] = 0.6;
  clamped[VM::idx::HEIGHT3] = -0.6;
  VM::Motion{.name=ArmorName::Infantry3}.clamp(clamped.data());
  require(clamped[VM::idx::HEIGHT2]==0 && clamped[VM::idx::HEIGHT3]==0 &&
          clamped[VM::idx::HEIGHT]==state[VM::idx::HEIGHT],"独立高度约束错误");
  auto outpost = state;
  outpost[VM::idx::OUTPOST_DZ1] = 0.02;
  outpost[VM::idx::OUTPOST_DZ2] = -0.03;
  require(std::abs(VM::armorPose<double>(outpost.data(),2,3,ArmorName::Outpost).translation().z()-0.17)<1e-12,
          "前哨高度受到四板车状态影响");

  ObsContext context;
  context.name = ArmorName::Infantry3;
  context.camera_matrix = (cv::Mat_<double>(3,3) << 1000,0,640,0,1000,480,0,0,1);
  context.distortion_coefficients = (cv::Mat_<double>(1,5) << -0.1,0.02,0.001,-0.001,0.0);
  context.camera_in_world.linear() << 0,0,1,-1,0,0,0,-1,0;
  Armor seed;
  seed.name = context.name;
  seed.xyz_in_world = VM::armorPose<double>(state.data(),0,4,context.name).translation();
  seed.ypr_in_world[0] = 0.25;
  EskfTargetConfig config;
  config.robust_corners = false;
  config.sigma_min_px = 0.3;
  config.sigma_along_by_length = config.sigma_perp_by_length = 0;
  config.iteration_num = 3;
  auto time = TimePoint{};
  EskfTarget target;
  target.reset(seed,config,time);
  require(target.covariance()(VM::idx::HEIGHT2,VM::idx::HEIGHT2)>0.1,
          "未观测板的高度不确定度过小");
  state[VM::idx::VYAW] = 1.5;
  int switches = 0, previous_id = -1;
  for (int frame=0; frame<1000; ++frame) {
    EskfTarget::State next;
    VM::Motion{.dt=0.01,.name=context.name}(state.data(),next.data());
    state = next;
    time += std::chrono::milliseconds(10);
    target.predictEkf(time);
    std::vector<MatchedArmor> observed;
    for (int id=0; id<4; ++id) {
      const auto pose = VM::armorPose<double>(state.data(),id,4,context.name);
      // 仅生成面向相机的真实板面投影；最后一段隐藏 2 号板。
      if (pose.linear().col(0).dot(pose.translation().normalized())<0.5 || (frame>=800 && id==2)) continue;
      const auto left = context.project(id,true,state);
      const auto right = context.project(id,false,state);
      Armor armor;
      armor.name = context.name;
      armor.points = {left.first,right.first,right.second,left.second};
      observed.emplace_back(id,armor);
    }
    if (!observed.empty()) {
      std::vector<Armor> detections;
      for (const auto& pair : observed) detections.push_back(pair.second);
      const auto matched = matchArmor(target,target.rawState(),context,detections);
      require(matched.size()==observed.size(),"不同高度装甲板未能关联");
      for (const auto& pair : matched) {
        const auto source = std::find_if(observed.begin(),observed.end(),[&](const auto& item) {
          return item.second.points == pair.second.points;
        });
        require(source!=observed.end() && source->first==pair.first,"换板关联编号不连续");
      }
      if (previous_id>=0 && previous_id!=matched.front().first) ++switches;
      previous_id = matched.front().first;
      target.update(matched,time,context);
    }
  }
  require(switches>4,"测试未覆盖换板");
  for (int id=1; id<4; ++id) {
    const int index = VM::armorHeightIndex(id,4,context.name);
    std::cout << "height " << id << " = " << target.rawState()[index] << '\n';
    require(std::abs(target.rawState()[index]-heights[id])<0.012,"独立高度未收敛或遮挡后遗失");
  }
  auto snapshot = runtime::toL4TargetState(target.snapshot());
  require(snapshot.has_value(),"规划状态适配失败");
  require(std::abs(snapshot->height_offset_2-target.rawState()[VM::idx::HEIGHT2])<1e-12,
          "规划接口丢失高度");
  require(std::abs(snapshot->covariance(HEIGHT_OFFSET_2,HEIGHT_OFFSET_3)-
    target.covariance()(VM::idx::HEIGHT2,VM::idx::HEIGHT3))<1e-12,"高度协方差映射错误");
  const auto prediction = L4Planning::Predictor{}.predict({*snapshot,time+std::chrono::milliseconds(100)});
  require(prediction.valid && prediction.armor_candidates.size()==4,"未预测全部装甲板");
  EskfTarget::State future;
  VM::Motion{.dt=0.1,.name=context.name}(state.data(),future.data());
  for (const auto& armor : prediction.armor_candidates) {
    const auto expected = VM::armorPose<double>(future.data(),armor.armor_id,4,context.name);
    require((armor.position_world-expected.translation()).norm()<0.025,"遮挡装甲板未来位置误差过大");
  }
  snapshot->filter_state.reset();
  const auto numeric = L4Planning::Predictor{}.predict({*snapshot,time});
  require(numeric.valid,"数值预测失败");
  for (const auto& armor : numeric.armor_candidates)
    require(std::abs(armor.position_world.z()-snapshot->center.z()-snapshot->armorHeightOffset(armor.armor_id))<1e-12,
            "数值预测丢失独立高度");
  auto uncertain = *snapshot;
  uncertain.yaw = -std::numbers::pi;
  uncertain.covariance.setZero();
  auto confident_prediction = L4Planning::Predictor{}.predict({uncertain,time});
  L4Planning::InPlateAimConfig aim_config;
  const auto confident_aim = L4Planning::queryInPlateAim(confident_prediction,
    confident_prediction.armor_candidates[2],{},time,0,aim_config);
  uncertain.covariance(HEIGHT_OFFSET_2,HEIGHT_OFFSET_2) = 0.01;
  const auto uncertain_prediction = L4Planning::Predictor{}.predict({uncertain,time});
  const auto uncertain_aim = L4Planning::queryInPlateAim(uncertain_prediction,
    uncertain_prediction.armor_candidates[2],{},time,0,aim_config);
  require(confident_aim.limits.y()>0 && uncertain_aim.limits.y()==0,
          "2 号板高度不确定度未进入瞄点范围");
  L5Control::FireConfig fire_config;
  fire_config.shoot_enable = true;
  fire_config.stop_fire_on_aim_error = false;
  L5Control::FireInput fire;
  fire.track_state = TrackState::Tracking;
  fire.compute_hit_diagnostics = false;
  fire.plan.valid = true;
  fire.plan.fire_permitted = true;
  fire.plan.armor_id = 2;
  fire.plan.impact_time = time;
  fire.plan.aim_point_barrel = {4,0,0.2};
  fire.target = target.snapshot();
  const L5Control::FireDecider decider(fire_config);
  for (int id=1; id<4; ++id) {
    fire.plan.armor_id = id;
    require(decider.decide(fire).fire_feasible,"充分观测且短时遮挡的装甲板应保留开火资格");
  }
  target.reset(seed,config,time);
  require(target.rawState()[VM::idx::HEIGHT2]==0 && target.rawState()[VM::idx::HEIGHT3]==0,
          "目标重新初始化未清空高度历史");
  fire.target = target.snapshot();
  for (int id=1; id<4; ++id) {
    fire.plan.armor_id = id;
    const auto decision = decider.decide(fire);
    require(!decision.fire_feasible && std::find(decision.reasons.begin(),decision.reasons.end(),
      L5Control::RejectReason::HeightUncertain)!=decision.reasons.end(),"未知高度装甲板必须禁止开火");
  }
  std::cout << "PASS 四块装甲板独立高度\n";
}
