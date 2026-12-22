#include "l3_planning/state.hpp"

#include "l3_planning/planner.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

namespace L4Planning {

namespace {

constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] const ArmorCandidate* findCandidate(
  const std::vector<ArmorCandidate>& candidates,
  std::optional<int> armor_id,
  bool require_valid = false) noexcept
{
  if (!armor_id.has_value()) {
    return nullptr;
  }
  const auto candidate = std::find_if(
    candidates.begin(),
    candidates.end(),
    [armor_id](const ArmorCandidate& item) {
      return item.armor.armor_id == *armor_id;
    });
  if (candidate == candidates.end() || (require_valid && !candidate->valid)) {
    return nullptr;
  }
  return &*candidate;
}

[[nodiscard]] const ArmorCandidate* bestScoredCandidate(
  const std::vector<ArmorCandidate>& candidates,
  std::optional<int> excluded_armor_id,
  bool require_within_window = false,
  bool require_entering_window = false,
  bool require_selectable_window = false) noexcept
{
  const ArmorCandidate* best = nullptr;
  for (const auto& candidate : candidates) {
    if (!candidate.valid
        || (excluded_armor_id.has_value()
            && candidate.armor.armor_id == *excluded_armor_id)
        || (require_within_window && !candidate.within_selection_window)
        || (require_entering_window
            && !candidate.entering_selection_window)
        || (require_selectable_window
            && !candidate.within_selection_window
            && !candidate.entering_selection_window)) {
      continue;
    }
    if (best == nullptr
        || candidate.score.quality > best->score.quality) {
      best = &candidate;
    }
  }
  return best;
}

[[nodiscard]] bool aimSettled(
  const ArmorCandidate& candidate,
  const PlannerConfig& config) noexcept
{
  const double yaw_threshold =
    config.switch_yaw_dead_zone * kPi / 180.0;
  const double pitch_threshold =
    config.switch_pitch_dead_zone * kPi / 180.0;
  const double effective_yaw_error =
    std::max(0.0, candidate.aim_yaw_error - candidate.aim_yaw_slack);
  const double effective_pitch_error =
    std::max(0.0, candidate.aim_pitch_error - candidate.aim_pitch_slack);
  return std::isfinite(candidate.aim_yaw_error)
         && std::isfinite(candidate.aim_pitch_error)
         && effective_yaw_error <= yaw_threshold
         && effective_pitch_error <= pitch_threshold;
}

[[nodiscard]] bool selectableWindow(
  const ArmorCandidate& candidate) noexcept
{
  // 锁定确认期间允许继续跟踪预进入区内的候选。
  return candidate.valid
         && (candidate.within_selection_window
             || candidate.entering_selection_window);
}

}  // namespace

SelectionResult Planner::selectArmor(
  const SelectionRequest& request,
  TimePoint selection_time,
  const PlannerConfig& config)
{
  const auto set_phase =
    [this, selection_time](ArmorTrackingPhase phase) {
      if (tracking_state_.phase != phase) {
        tracking_state_.phase = phase;
        tracking_state_.phase_started_at = selection_time;
      }
    };
  const auto finish =
    [this](const ArmorCandidate* candidate,
           bool tracked_ready,
           SelectionReason reason) {
      SelectionResult result;
      result.phase = tracking_state_.phase;
      result.tracked_ready = tracked_ready;
      result.reason = reason;
      if (candidate != nullptr) {
        result.selected = *candidate;
        result.valid = candidate->valid;
      }
      return result;
    };
  const auto choose_next =
    [&request](std::optional<int> excluded_armor_id) {
      const ArmorCandidate* next = bestScoredCandidate(
        request.candidates,
        excluded_armor_id,
        true,
        false);
      if (next != nullptr) {
        return next;
      }
      return bestScoredCandidate(
        request.candidates,
        excluded_armor_id,
        false,
        true);
    };
  const auto begin_switch =
    [this, &set_phase, &finish, &request, &config](
      const ArmorCandidate* candidate,
      SelectionReason reason) {
      if (candidate == nullptr) {
        return finish(nullptr, false, SelectionReason::NoCandidate);
      }
      tracking_state_.next_armor_id = candidate->armor.armor_id;
      tracking_state_.current_lost_frames = 0;
      tracking_state_.next_stable_frames = 0;
      set_phase(ArmorTrackingPhase::Switching);
      if (aimSettled(*candidate, config)) {
        set_phase(ArmorTrackingPhase::Stabilizing);
        tracking_state_.next_stable_frames =
          request.observation_fresh ? 1 : 0;
      }
      return finish(candidate, false, reason);
    };

  // 一次调用最多连续跨越两个瞬时状态，例如 Switching -> Stabilizing
  // -> Tracking（lock_stable_frames == 1），循环上限用于防止错误状态自旋。
  for (int transition = 0; transition < 4; ++transition) {
    switch (tracking_state_.phase) {
      case ArmorTrackingPhase::Unlocked: {
        const ArmorCandidate* selected = findCandidate(
          request.candidates, request.preferred_armor_id, true);
        if (selected == nullptr) {
          selected = choose_next(std::nullopt);
        }
        if (selected == nullptr) {
          return finish(nullptr, false, SelectionReason::NoCandidate);
        }

        tracking_state_.next_armor_id = selected->armor.armor_id;
        tracking_state_.next_stable_frames = 0;
        if (aimSettled(*selected, config)) {
          set_phase(ArmorTrackingPhase::Stabilizing);
          tracking_state_.next_stable_frames =
            request.observation_fresh ? 1 : 0;
          if (tracking_state_.next_stable_frames
              >= config.lock_stable_frames) {
            tracking_state_.current_armor_id =
              tracking_state_.next_armor_id;
            tracking_state_.next_armor_id.reset();
            tracking_state_.current_lost_frames = 0;
            set_phase(ArmorTrackingPhase::Tracking);
            return finish(
              selected,
              request.observation_fresh,
              SelectionReason::LockConfirmed);
          }
          return finish(
            selected, false, SelectionReason::Stabilizing);
        }

        set_phase(ArmorTrackingPhase::Switching);
        return finish(
          selected, false, SelectionReason::InitialLock);
      }

      case ArmorTrackingPhase::Tracking: {
        if (was_gap_waiting_) {
          const auto* next = bestScoredCandidate(request.candidates, std::nullopt, true);
          tracking_state_.score_candidate_id.reset();
          tracking_state_.score_stable_frames = 0;
          if (next && request.observation_fresh && aimSettled(*next, config)) {
            tracking_state_.current_armor_id = next->armor.armor_id;
            return finish(next, true, SelectionReason::LockConfirmed);
          }
          return begin_switch(next, SelectionReason::SwitchToCandidate);
        }
        const ArmorCandidate* current = findCandidate(
          request.candidates,
          tracking_state_.current_armor_id,
          true);
        if (current == nullptr) {
          tracking_state_.score_candidate_id.reset();
          tracking_state_.score_stable_frames = 0;
          ++tracking_state_.current_lost_frames;
          // 当前装甲板短暂失效时保留锁定 ID，避免单帧预测、弹道或
          // 迭代失败导致立即换板；宽限期内不返回候选，因此禁止开火。
          if (tracking_state_.current_lost_frames
              <= config.max_lost_frames) {
            return finish(nullptr, false, SelectionReason::NoCandidate);
          }

          const ArmorCandidate* next =
            choose_next(tracking_state_.current_armor_id);
          if (next != nullptr) {
            return begin_switch(
              next, SelectionReason::SwitchToCandidate);
          }
          resetTracking();
          return finish(nullptr, false, SelectionReason::NoCandidate);
        }

        tracking_state_.current_lost_frames = 0;

        // 当前板离开固定选板窗口后，直接寻找接替板；窗口内的主动
        // 换板仍须满足评分优势和连续帧确认。
        if (!current->within_selection_window) {
          tracking_state_.score_candidate_id.reset();
          tracking_state_.score_stable_frames = 0;
          const ArmorCandidate* next = bestScoredCandidate(
            request.candidates,
            tracking_state_.current_armor_id,
            true,
            false);
          if (next == nullptr) {
            next = bestScoredCandidate(
              request.candidates,
              tracking_state_.current_armor_id,
              false,
              true);
          }
          if (next != nullptr) {
            return begin_switch(
              next, SelectionReason::SwitchToCandidate);
          }
          // 选板窗口之间可能有短暂空隙。保持已知实体板和瞄点状态，
          // 等接替板进入可选区；本段 tracked_ready=false，明确禁止开火。
          return finish(current, false, SelectionReason::KeepCurrent);
        }

        if (holding_armor_) {
          tracking_state_.score_candidate_id.reset();
          tracking_state_.score_stable_frames = 0;
          return finish(current, request.observation_fresh, SelectionReason::KeepCurrent);
        }
        const ArmorCandidate* best = bestScoredCandidate(
          request.candidates,
          tracking_state_.current_armor_id,
          false,
          false,
          true);
        if (best != nullptr
            && best->score.quality
                 > current->score.quality + config.score_switch_threshold
            && request.observation_fresh) {
          if (tracking_state_.score_candidate_id
              == best->armor.armor_id) {
            ++tracking_state_.score_stable_frames;
          } else {
            tracking_state_.score_candidate_id = best->armor.armor_id;
            tracking_state_.score_stable_frames = 1;
          }
          if (tracking_state_.score_stable_frames
              >= config.score_switch_stable_frames) {
            tracking_state_.score_candidate_id.reset();
            tracking_state_.score_stable_frames = 0;
            return begin_switch(
              best, SelectionReason::SwitchToCandidate);
          }
        } else {
          tracking_state_.score_candidate_id.reset();
          tracking_state_.score_stable_frames = 0;
        }
        return finish(
          current,
          request.observation_fresh,
          SelectionReason::KeepCurrent);
      }

      case ArmorTrackingPhase::Switching: {
        const ArmorCandidate* next = findCandidate(
          request.candidates,
          tracking_state_.next_armor_id,
          true);
        if (next == nullptr || !selectableWindow(*next)) {
          const std::optional<int> expired_next_id =
            tracking_state_.next_armor_id;
          next = choose_next(expired_next_id);
          if (next == nullptr) {
            resetTracking();
            return finish(nullptr, false, SelectionReason::NoCandidate);
          }
          if (tracking_state_.current_armor_id
              == next->armor.armor_id) {
            tracking_state_.next_armor_id.reset();
            tracking_state_.current_lost_frames = 0;
            tracking_state_.next_stable_frames = 0;
            set_phase(ArmorTrackingPhase::Tracking);
            return finish(
              next,
              request.observation_fresh,
              SelectionReason::KeepCurrent);
          }
          return begin_switch(
            next, SelectionReason::SwitchToCandidate);
        }
        tracking_state_.current_lost_frames = 0;

        if (!aimSettled(*next, config)) {
          return finish(
            next, false, SelectionReason::SwitchToCandidate);
        }
        set_phase(ArmorTrackingPhase::Stabilizing);
        tracking_state_.next_stable_frames =
          request.observation_fresh ? 1 : 0;
        if (tracking_state_.next_stable_frames
            < config.lock_stable_frames) {
          return finish(
            next, false, SelectionReason::Stabilizing);
        }
        // lock_stable_frames == 1 时在同一周期继续完成锁定。
        continue;
      }

      case ArmorTrackingPhase::Stabilizing: {
        const ArmorCandidate* next = findCandidate(
          request.candidates,
          tracking_state_.next_armor_id,
          true);
        if (next == nullptr || !selectableWindow(*next)) {
          const std::optional<int> expired_next_id =
            tracking_state_.next_armor_id;
          next = choose_next(expired_next_id);
          if (next == nullptr) {
            resetTracking();
            return finish(nullptr, false, SelectionReason::NoCandidate);
          }
          if (tracking_state_.current_armor_id
              == next->armor.armor_id) {
            tracking_state_.next_armor_id.reset();
            tracking_state_.current_lost_frames = 0;
            tracking_state_.next_stable_frames = 0;
            set_phase(ArmorTrackingPhase::Tracking);
            return finish(
              next,
              request.observation_fresh,
              SelectionReason::KeepCurrent);
          }
          return begin_switch(
            next, SelectionReason::SwitchToCandidate);
        }
        tracking_state_.current_lost_frames = 0;

        if (!aimSettled(*next, config)) {
          tracking_state_.next_stable_frames = 0;
          set_phase(ArmorTrackingPhase::Switching);
          return finish(
            next, false, SelectionReason::SwitchToCandidate);
        }
        if (request.observation_fresh) {
          ++tracking_state_.next_stable_frames;
        } else {
          tracking_state_.next_stable_frames = 0;
        }
        if (tracking_state_.next_stable_frames
            < config.lock_stable_frames) {
          return finish(
            next, false, SelectionReason::Stabilizing);
        }

        tracking_state_.current_armor_id =
          tracking_state_.next_armor_id;
        tracking_state_.next_armor_id.reset();
        tracking_state_.current_lost_frames = 0;
        tracking_state_.next_stable_frames = 0;
        set_phase(ArmorTrackingPhase::Tracking);
        return finish(
          next,
          request.observation_fresh,
          SelectionReason::LockConfirmed);
      }
    }
  }

  tracking_state_ = {};
  return finish(nullptr, false, SelectionReason::NoCandidate);
}

SelectionResult Planner::selectCenterTarget(
  const ArmorCandidate& candidate,
  bool observation_fresh,
  TimePoint selection_time,
  const PlannerConfig& config)
{
  const auto set_phase =
    [this, selection_time](ArmorTrackingPhase phase) {
      if (tracking_state_.phase != phase) {
        tracking_state_.phase = phase;
        tracking_state_.phase_started_at = selection_time;
      }
    };
  const auto finish =
    [this](const ArmorCandidate* selected,
           bool tracked_ready,
           SelectionReason reason) {
      SelectionResult result;
      result.phase = tracking_state_.phase;
      result.tracked_ready = tracked_ready;
      result.reason = reason;
      if (selected != nullptr) {
        result.selected = *selected;
        result.valid = selected->valid;
      }
      return result;
    };

  if (!candidate.valid) {
    ++tracking_state_.current_lost_frames;
    if (tracking_state_.current_lost_frames <= config.max_lost_frames) {
      return finish(nullptr, false, SelectionReason::NoCandidate);
    }
    resetTracking();
    return finish(nullptr, false, SelectionReason::NoCandidate);
  }
  tracking_state_.current_lost_frames = 0;

  const double yaw_threshold = config.center_aim.settle_yaw_deg * kPi / 180.0;
  const double pitch_threshold = config.center_aim.settle_pitch_deg * kPi / 180.0;
  const bool settled =
    std::isfinite(candidate.aim_yaw_error)
    && std::isfinite(candidate.aim_pitch_error)
    && candidate.aim_yaw_error <= yaw_threshold
    && candidate.aim_pitch_error <= pitch_threshold;
  const int required_stable = std::max(1, config.center_aim.lock_stable_frames);

  switch (tracking_state_.phase) {
    case ArmorTrackingPhase::Unlocked:
    case ArmorTrackingPhase::Switching: {
      tracking_state_.next_armor_id = candidate.armor.armor_id;
      if (settled) {
        set_phase(ArmorTrackingPhase::Stabilizing);
        tracking_state_.next_stable_frames = observation_fresh ? 1 : 0;
        if (tracking_state_.next_stable_frames >= required_stable) {
          tracking_state_.current_armor_id = candidate.armor.armor_id;
          tracking_state_.next_armor_id.reset();
          tracking_state_.next_stable_frames = 0;
          set_phase(ArmorTrackingPhase::Tracking);
          return finish(&candidate, observation_fresh, SelectionReason::LockConfirmed);
        }
        return finish(&candidate, false, SelectionReason::Stabilizing);
      }
      set_phase(ArmorTrackingPhase::Switching);
      tracking_state_.next_stable_frames = 0;
      return finish(&candidate, false, SelectionReason::InitialLock);
    }

    case ArmorTrackingPhase::Stabilizing: {
      tracking_state_.next_armor_id = candidate.armor.armor_id;
      if (!settled) {
        tracking_state_.next_stable_frames = 0;
        set_phase(ArmorTrackingPhase::Switching);
        return finish(&candidate, false, SelectionReason::SwitchToCandidate);
      }
      tracking_state_.next_stable_frames =
        observation_fresh ? (tracking_state_.next_stable_frames + 1) : 0;
      if (tracking_state_.next_stable_frames >= required_stable) {
        tracking_state_.current_armor_id = candidate.armor.armor_id;
        tracking_state_.next_armor_id.reset();
        tracking_state_.next_stable_frames = 0;
        set_phase(ArmorTrackingPhase::Tracking);
        return finish(&candidate, observation_fresh, SelectionReason::LockConfirmed);
      }
      return finish(&candidate, false, SelectionReason::Stabilizing);
    }

    case ArmorTrackingPhase::Tracking: {
      if (was_gap_waiting_ && (!settled || !observation_fresh)) {
        tracking_state_.next_armor_id = candidate.armor.armor_id;
        tracking_state_.next_stable_frames = 0;
        set_phase(ArmorTrackingPhase::Switching);
        return finish(&candidate, false, SelectionReason::SwitchToCandidate);
      }
      // 锁心模式锁定的是整车中心，装甲板轮换经过中心线时不触发切板断火。
      tracking_state_.current_armor_id = candidate.armor.armor_id;
      return finish(&candidate, observation_fresh, SelectionReason::KeepCurrent);
    }
  }

  tracking_state_ = {};
  return finish(nullptr, false, SelectionReason::NoCandidate);
}

}  // namespace L4Planning
