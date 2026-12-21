import { bindSettingsEvents, renderSettings } from "../pages/settings";
import { mountPage } from "../shell";

mountPage("settings", "Settings", renderSettings, bindSettingsEvents);
