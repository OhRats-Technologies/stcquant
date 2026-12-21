import { bindModelsEvents, renderModels } from "../pages/models";
import { mountPage } from "../shell";

mountPage("models", "Models", renderModels, bindModelsEvents, { flush: true });
