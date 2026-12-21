import { bindLogsEvents, renderLogs } from "../pages/logs";
import { mountPage } from "../shell";

mountPage("logs", "Logs", renderLogs, bindLogsEvents, { flush: true });
