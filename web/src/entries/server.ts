import { bindServerEvents, renderServer } from "../pages/server";
import { mountPage } from "../shell";

mountPage("server", "Server", renderServer, bindServerEvents, { flush: true });
