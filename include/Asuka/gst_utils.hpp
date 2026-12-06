/**
 * @file gst_utils.hpp
 * @date 2026/12/06
 * @author Sokyoei
 *
 *
 */

#pragma once
#ifndef ASUKA_GST_UTILS_HPP
#define ASUKA_GST_UTILS_HPP

#include <gst/gst.h>
#include <spdlog/spdlog.h>

namespace Asuka::Gst {
template <typename Derived>
class GstManager {
public:
    GstManager();
    ~GstManager();
    gboolean bus_callback(GstBus* bus, GstMessage* msg, gpointer loop) {
        return static_cast<Derived*>(this)->__bus_callback(bus, msg, loop);
    }

protected:
    gboolean __bus_callback(GstBus* bus, GstMessage* msg, gpointer loop) {
        auto* main_loop = static_cast<GMainLoop*>(loop);
        switch (GST_MESSAGE_TYPE(msg)) {
            case GST_MESSAGE_EOS:
                SPDLOG_ERROR("End-of-stream");
                g_main_loop_quit(main_loop);
                break;
            case GST_MESSAGE_WARNING: {
                GError* err = nullptr;
                gchar* debug = nullptr;
                gst_message_parse_warning(msg, &err, &debug);
                SPDLOG_WARN("Warning: {}: {}", err->message, debug);
                g_error_free(err);
                g_free(debug);
                break;
            }
            case GST_MESSAGE_ERROR: {
                GError* err = nullptr;
                gchar* debug = nullptr;
                gst_message_parse_error(msg, &err, &debug);
                SPDLOG_ERROR("ERROR: {}: {}", err->message, debug);
                g_error_free(err);
                g_free(debug);
                g_main_loop_quit(main_loop);
                break;
            }
            default:
                break;
        }
        return TRUE;
    }

private:
    GstElement* _element;
    GstElement* _pipeline = nullptr;                      // 管道
    GstBus* _bus = nullptr;                               // 总线
    GstMessage* _message = nullptr;                       // 消息
    GError* _error = nullptr;                             // 错误
    GstStateChangeReturn ret = GST_STATE_CHANGE_FAILURE;  // 状态变化返回值
};
}  // namespace Asuka::Gst

#endif  // ASUKA_GST_UTILS_HPP
