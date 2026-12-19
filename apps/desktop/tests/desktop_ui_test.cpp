#include "lion/desktop/desktop_controller.hpp"
#include "lion/desktop/generation_adapter.hpp"

#include <QObject>
#include <QQmlApplicationEngine>
#include <QQmlComponent>
#include <QQuickItem>
#include <QQuickWindow>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QTest>
#include <QUrl>

#include <filesystem>
#include <memory>

namespace {

class FakeAdapter final : public lion::desktop::GenerationAdapter {
public:
    bool isSimulation() const noexcept override
    {
        return true;
    }

    lion::desktop::AdapterState state() const noexcept override
    {
        return state_;
    }

    void loadModel(const std::filesystem::path& path,
                   lion::desktop::LoadCallback callback) override
    {
        last_model = path;
        state_ = load_success_
                     ? lion::desktop::AdapterState::ready
                     : lion::desktop::AdapterState::error;
        if (callback) {
            callback(lion::desktop::ModelLoadResult{
                load_success_,
                load_success_ ? "Modelo simulado carregado." : "Falha simulada.",
                load_success_ ? 12.0 : 0.0});
        }
    }

    void unloadModel() override
    {
        state_ = lion::desktop::AdapterState::idle;
    }

    bool beginGeneration(
        const lion::desktop::GenerationRequest& request,
        lion::desktop::TokenCallback on_token,
        lion::desktop::TelemetryCallback on_telemetry,
        lion::desktop::FinishedCallback on_finished) override
    {
        if (state_ != lion::desktop::AdapterState::ready) {
            return false;
        }
        last_request = request;
        state_ = lion::desktop::AdapterState::generating;
        token_callback = std::move(on_token);
        telemetry_callback = std::move(on_telemetry);
        finished_callback = std::move(on_finished);
        return true;
    }

    void requestStop() override
    {
        stop_requested = true;
    }

    void clearSession() override
    {
        clear_requested = true;
    }

    void emitToken(const std::string& text)
    {
        if (token_callback) {
            token_callback(text);
        }
    }

    void emitTelemetry()
    {
        lion::desktop::Telemetry telemetry;
        telemetry.prompt_tokens = 4;
        telemetry.generated_tokens = 2;
        telemetry.ttft_ms = 25.0;
        telemetry.prefill_tokens_per_second = 160.0;
        telemetry.decode_tokens_per_second = 48.0;
        telemetry.ram_used_mb = 128.0;
        if (telemetry_callback) {
            telemetry_callback(telemetry);
        }
    }

    void finish(lion::desktop::FinishReason reason)
    {
        state_ = lion::desktop::AdapterState::ready;
        if (finished_callback) {
            lion::desktop::Telemetry telemetry;
            telemetry.prompt_tokens = 4;
            telemetry.generated_tokens = 2;
            telemetry.ttft_ms = 25.0;
            telemetry.prefill_tokens_per_second = 160.0;
            telemetry.decode_tokens_per_second = 48.0;
            telemetry.ram_used_mb = 128.0;
            finished_callback(lion::desktop::GenerationResult{reason, "Concluido.", telemetry});
        }
    }

    bool load_success_ = true;
    bool stop_requested = false;
    bool clear_requested = false;
    lion::desktop::AdapterState state_ = lion::desktop::AdapterState::idle;
    std::filesystem::path last_model;
    lion::desktop::GenerationRequest last_request;
    lion::desktop::TokenCallback token_callback;
    lion::desktop::TelemetryCallback telemetry_callback;
    lion::desktop::FinishedCallback finished_callback;
};

} // namespace

class DesktopUiTest final : public QObject {
    Q_OBJECT

private slots:
    void initialStateIsExplicitlySimulated();
    void loadAndGenerateStreamsMessages();
    void stopAndClearResetTheSession();
    void loadFailureIsVisible();
    void qmlSurfaceContainsAccessibleControls();
    void chatScrollFollowsOnlyAtEnd();
    void ttftValueFitsAtDefaultSize();
    void streamingTextIsVisibleBeforeCompletion();
};

void DesktopUiTest::initialStateIsExplicitlySimulated()
{
    auto adapter = std::make_shared<FakeAdapter>();
    lion::desktop::DesktopController controller(adapter);

    QVERIFY(controller.simulation());
    QCOMPARE(controller.modelState(), QStringLiteral("Nenhum modelo"));
    QVERIFY(!controller.canSend());
    QVERIFY(controller.messages().isEmpty());
}

void DesktopUiTest::loadAndGenerateStreamsMessages()
{
    auto adapter = std::make_shared<FakeAdapter>();
    lion::desktop::DesktopController controller(adapter);

    controller.loadModel(QUrl::fromLocalFile(QStringLiteral("C:/tmp/model.gguf")));
    QCOMPARE(controller.modelState(), QStringLiteral("Pronto"));
    QVERIFY(controller.canSend());

    controller.sendPrompt(QStringLiteral("Ola"));
    QVERIFY(controller.generating());
    QCOMPARE(controller.messages().size(), 2);
    QCOMPARE(adapter->last_request.prompt, std::string("Ola"));

    adapter->emitToken("Resposta ");
    adapter->emitToken("simulada");
    adapter->emitTelemetry();
    adapter->finish(lion::desktop::FinishReason::end_of_sequence);

    QVERIFY(!controller.generating());
    QCOMPARE(controller.messages().size(), 2);
    const auto assistant = controller.messages().at(1).toMap();
    QCOMPARE(assistant.value(QStringLiteral("body")).toString(),
             QStringLiteral("Resposta simulada"));
    QCOMPARE(controller.telemetry().value(QStringLiteral("decode_tps")).toDouble(),
             48.0);
}

void DesktopUiTest::stopAndClearResetTheSession()
{
    auto adapter = std::make_shared<FakeAdapter>();
    lion::desktop::DesktopController controller(adapter);

    controller.loadModel(QUrl::fromLocalFile(QStringLiteral("C:/tmp/model.gguf")));
    controller.sendPrompt(QStringLiteral("Teste"));
    controller.stopGeneration();
    QVERIFY(adapter->stop_requested);

    adapter->finish(lion::desktop::FinishReason::cancelled);
    QVERIFY(!controller.generating());

    controller.clearSession();
    QVERIFY(adapter->clear_requested);
    QVERIFY(controller.messages().isEmpty());
    QVERIFY(controller.telemetry().isEmpty());
}

void DesktopUiTest::loadFailureIsVisible()
{
    auto adapter = std::make_shared<FakeAdapter>();
    adapter->load_success_ = false;
    lion::desktop::DesktopController controller(adapter);

    controller.loadModel(QUrl::fromLocalFile(QStringLiteral("C:/tmp/model.gguf")));
    QCOMPARE(controller.modelState(), QStringLiteral("Erro"));
    QCOMPARE(controller.errorMessage(), QStringLiteral("Falha simulada."));
    QVERIFY(!controller.canSend());
}

void DesktopUiTest::qmlSurfaceContainsAccessibleControls()
{
    QQmlApplicationEngine engine;
    engine.loadFromModule("LionEngine.Desktop", "Main");
    QVERIFY(!engine.rootObjects().isEmpty());

    auto* root = engine.rootObjects().constFirst();
    QVERIFY(root->findChild<QObject*>(QStringLiteral("promptInput")));
    QVERIFY(root->findChild<QObject*>(QStringLiteral("sendButton")));
    QVERIFY(root->findChild<QObject*>(QStringLiteral("stopButton")));
    QVERIFY(root->findChild<QObject*>(QStringLiteral("clearButton")));
    QVERIFY(root->findChild<QObject*>(QStringLiteral("modelLoadButton")));
    QVERIFY(root->findChild<QObject*>(QStringLiteral("modelUnloadButton")));
}

void DesktopUiTest::chatScrollFollowsOnlyAtEnd()
{
    QQmlApplicationEngine engine;
    engine.loadFromModule("LionEngine.Desktop", "Main");
    QVERIFY(!engine.rootObjects().isEmpty());
    auto* list = engine.rootObjects().constFirst()->findChild<QObject*>(QStringLiteral("messageList"));
    QVERIFY(list);

    QVariantList messages;
    for (int i = 0; i < 30; ++i) {
        messages.append(QVariantMap{{"author", "user"}, {"body", QString(120, 'x')}, {"pending", false}});
    }
    QVERIFY(list->setProperty("model", messages));
    QTRY_VERIFY(list->property("contentHeight").toReal() > list->property("height").toReal());
    QTRY_VERIFY(list->property("atYEnd").toBool());

    QVERIFY(list->setProperty("contentY", 0));
    QVERIFY(QMetaObject::invokeMethod(list, "movementEnded"));
    QVERIFY(!list->property("followLatest").toBool());
    messages.append(QVariantMap{{"author", "assistant"}, {"body", QString(120, 'y')}, {"pending", false}});
    QVERIFY(list->setProperty("model", messages));
    QTest::qWait(100);
    QVERIFY(!list->property("atYEnd").toBool());
    QVERIFY(list->property("contentY").toReal() < 2.0);

    QVERIFY(QMetaObject::invokeMethod(list, "positionViewAtEnd"));
    QTRY_VERIFY(list->property("atYEnd").toBool());
    QVERIFY(QMetaObject::invokeMethod(list, "movementEnded"));
    messages.append(QVariantMap{{"author", "assistant"}, {"body", QString(120, 'z')}, {"pending", false}});
    QVERIFY(list->setProperty("model", messages));
    QTRY_VERIFY(list->property("atYEnd").toBool());
    auto last = messages.last().toMap();
    last.insert(QStringLiteral("body"), QString(3000, 'z'));
    messages.last() = last;
    const auto oldHeight = list->property("contentHeight").toReal();
    QVERIFY(list->setProperty("model", messages));
    QTRY_VERIFY(list->property("contentHeight").toReal() > oldHeight);
    QTRY_VERIFY(list->property("atYEnd").toBool());
}

void DesktopUiTest::ttftValueFitsAtDefaultSize()
{
    QQmlApplicationEngine engine;
    engine.loadFromModule("LionEngine.Desktop", "Main");
    QVERIFY(!engine.rootObjects().isEmpty());
    auto* root = engine.rootObjects().constFirst();
    QVERIFY(root->setProperty("width", 1280));
    QVERIFY(root->setProperty("height", 830));
    auto* tile = root->findChild<QObject*>(QStringLiteral("ttftMetric"));
    QVERIFY(tile);
    QVERIFY(tile->setProperty("value", QStringLiteral("7830.6 ms")));
    auto* text = tile->findChild<QObject*>(QStringLiteral("metricValueText"));
    QVERIFY(text);
    QTRY_VERIFY(text->property("width").toReal() > 0);
    QTRY_VERIFY(!text->property("truncated").toBool());
    QCOMPARE(text->property("text").toString(), QStringLiteral("7830.6 ms"));
    QVERIFY(text->property("paintedHeight").toReal() <= text->property("height").toReal() + 1);
}

void DesktopUiTest::streamingTextIsVisibleBeforeCompletion()
{
    QQmlApplicationEngine engine;
    QQmlComponent component(&engine, QUrl(QStringLiteral(
        "qrc:/qt/qml/LionEngine/Desktop/qml/MessageBubble.qml")));
    std::unique_ptr<QObject> bubble(component.create());
    QVERIFY2(bubble, qPrintable(component.errorString()));
    auto* item = qobject_cast<QQuickItem*>(bubble.get());
    QVERIFY(item);
    QQuickWindow window;
    window.resize(500, 300);
    item->setParentItem(window.contentItem());
    item->setWidth(400);
    QVERIFY(item->setProperty("pending", true));
    window.show();
    auto* body = item->findChild<QQuickItem*>(QStringLiteral("messageBodyText"));
    QVERIFY(body);
    QTRY_VERIFY(body->isVisible());
    QCOMPARE(body->property("text").toString(), QStringLiteral("Gerando resposta..."));
    QVERIFY(item->setProperty("body", QStringLiteral("Primeiro trecho")));
    QTRY_COMPARE(body->property("text").toString(), QStringLiteral("Primeiro trecho"));
    QVERIFY(body->isVisible());
    QVERIFY(body->width() > 0 && body->height() > 0);
    QVERIFY(item->property("pending").toBool());
    QVERIFY(item->setProperty("body", QStringLiteral("Primeiro trecho seguinte")));
    QTRY_COMPARE(body->property("text").toString(), QStringLiteral("Primeiro trecho seguinte"));
}

QTEST_MAIN(DesktopUiTest)
#include "desktop_ui_test.moc"
